import asyncio
import json
import logging
import os
import re
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import discord
from discord.ext import commands
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("MQAI")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
COMMAND_PREFIX = "!!"
AI_CHANNELS_FILE = Path(__file__).resolve().parent / "ai_channels.json"
CHANNEL_ID_PATTERN = re.compile(r"^(?:<#(\d{15,25})>|(\d{15,25}))$")
USER_ID_PATTERN = re.compile(r"^(?:<@!?(\d{15,25})>|(\d{15,25}))$")
ROLE_ID_PATTERN = re.compile(r"^(?:<@&(\d{15,25})>|(\d{15,25}))$")

DISCORD_MAX_LENGTH = 2000
REQUEST_TIMEOUT_SECONDS = 30.0
MAX_TOOL_ROUNDS = 4
MAX_LIST_ITEMS = 50
MAX_MEMBER_RESULTS = 20
MAX_TIMEOUT_MINUTES = 28 * 24 * 60  # Discord limit: 28 days
MAX_SLOWMODE_SECONDS = 21600  # Discord limit: 6 hours
MAX_PURGE_MESSAGES = 100  # Discord bulk delete limit
AUDIT_REASON_MAX_LEN = 512
EMPTY_PROMPT_REPLY = "Bạn hãy nhập câu hỏi sau `@MQAI` hoặc `MQAI` nhé!"

PREFIX_PATTERN = re.compile(r"^\s*mqai(?:\s*[,:]\s*|\s+|$)", re.IGNORECASE)

MODERATION_PERMISSIONS: tuple[tuple[str, str], ...] = (
    ("kick_members", "Kick Members"),
    ("ban_members", "Ban Members"),
    ("moderate_members", "Moderate Members (Timeout)"),
    ("manage_roles", "Manage Roles"),
    ("manage_channels", "Manage Channels"),
    ("manage_messages", "Manage Messages"),
)

MODERATION_TOOL_PERMISSIONS: dict[str, tuple[str, str]] = {
    "kick_member": ("kick_members", "Kick Members"),
    "ban_member": ("ban_members", "Ban Members"),
    "timeout_member": ("moderate_members", "Moderate Members (Timeout)"),
    "assign_role": ("manage_roles", "Manage Roles"),
    "remove_role": ("manage_roles", "Manage Roles"),
    "edit_role_permissions": ("manage_roles", "Manage Roles"),
    "move_role_position": ("manage_roles", "Manage Roles"),
    "create_channel": ("manage_channels", "Manage Channels"),
    "edit_channel": ("manage_channels", "Manage Channels"),
    "delete_channel": ("manage_channels", "Manage Channels"),
    "purge_messages": ("manage_messages", "Manage Messages"),
}

MODERATION_TOOL_LABELS: dict[str, str] = {
    "kick_member": "kick thành viên",
    "ban_member": "ban thành viên",
    "timeout_member": "timeout thành viên",
    "assign_role": "gán role",
    "remove_role": "gỡ role",
    "edit_role_permissions": "chỉnh sửa quyền role",
    "move_role_position": "đổi thứ hạng role",
    "create_channel": "tạo kênh",
    "edit_channel": "chỉnh sửa kênh",
    "delete_channel": "xóa kênh",
    "purge_messages": "xóa tin nhắn",
}

ACTOR_DENIAL_ERRORS: frozenset[str] = frozenset({
    "actor_missing_permission",
    "actor_role_too_low",
    "actor_missing_target_permission",
    "position_above_actor",
})

SYSTEM_INSTRUCTION = (
    "Bạn là MQAI, một trợ lý AI và quản lý trên Discord. "
    "Hãy trả lời ngắn gọn, súc tích và đi thẳng vào trọng tâm. "
    "Ưu tiên tiếng Việt (trừ khi người dùng hỏi bằng ngôn ngữ khác). "
    "Không lan man và giữ câu trả lời trong khoảng 3-4 câu nếu không thực sự cần thiết. "
    "Mỗi tin nhắn trong server có kèm dòng thông tin [Người gọi: ...] liệt kê quyền moderator hiện có và đang thiếu của người dùng. "
    "Khi người dùng hỏi thông tin thực tế của server (số thành viên, kênh, vai trò, danh sách thành viên, permission của role) "
    "hoặc yêu cầu hành động quản lý (kick, ban, timeout, thêm/gỡ role cho thành viên, sửa permission/thứ hạng role, tạo/sửa/xóa kênh, xóa N tin nhắn gần nhất), "
    "HÃY kiểm tra quyền của người gọi: nếu người gọi đủ quyền, gọi công cụ (tool) để thực hiện như bình thường; "
    "nếu người gọi không đủ quyền hoặc tool trả về lỗi thiếu quyền/thứ hạng thấp, HÃY từ chối và nêu rõ lý do "
    "(quyền nào đang thiếu hoặc role quá thấp) — tuyệt đối không nói đã thực hiện thành công nếu tool trả về lỗi. "
    "Nếu người dùng hỏi họ có quyền dùng lệnh moderator nào không, hãy trả lời trực tiếp dựa trên dòng [Người gọi: ...]. "
    "Nếu tool yêu cầu xác nhận mục tiêu trùng tên, hãy giải thích ngắn gọn cho người dùng."
)

PLACEHOLDER_VALUES = {
    "",
    "your_discord_bot_token_here",
    "your_gemini_api_key_here",
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    discord_token: str
    gemini_api_key: str
    gemini_model: str
    max_output_tokens: int
    max_input_chars: int
    max_context_turns: int
    context_ttl_seconds: int
    context_entry_max_chars: int


def _parse_positive_int(env_name: str, default: int) -> int:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        if value <= 0:
            raise ValueError("phải lớn hơn 0")
        return value
    except ValueError as exc:
        logger.warning(
            "Giá trị %s=%r không hợp lệ (%s). Dùng mặc định %d.",
            env_name,
            raw,
            exc,
            default,
        )
        return default


def load_config() -> Config:
    load_dotenv()

    discord_token = os.getenv("DISCORD_TOKEN", "").strip()
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    max_output_tokens = _parse_positive_int("MAX_OUTPUT_TOKENS", 250)
    max_input_chars = _parse_positive_int("MAX_INPUT_CHARS", 500)
    max_context_turns = _parse_positive_int("MAX_CONTEXT_TURNS", 3)
    context_ttl_seconds = _parse_positive_int("CONTEXT_TTL_SECONDS", 600)
    context_entry_max_chars = _parse_positive_int("CONTEXT_ENTRY_MAX_CHARS", 300)

    missing: list[str] = []
    if discord_token in PLACEHOLDER_VALUES:
        missing.append("DISCORD_TOKEN")
    if gemini_api_key in PLACEHOLDER_VALUES:
        missing.append("GEMINI_API_KEY")

    if missing:
        logger.error(
            "Thiếu biến môi trường bắt buộc trong file .env: %s. "
            "Hãy sao chép .env.example thành .env và điền đầy đủ khóa API.",
            ", ".join(missing),
        )
        sys.exit(1)

    return Config(
        discord_token=discord_token,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        max_output_tokens=max_output_tokens,
        max_input_chars=max_input_chars,
        max_context_turns=max_context_turns,
        context_ttl_seconds=context_ttl_seconds,
        context_entry_max_chars=context_entry_max_chars,
    )




@dataclass(frozen=True)
class _ContextEntry:
    role: str  # "user" or "model"
    text: str
    timestamp: float


def _compact_context_text(text: str, max_chars: int) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_channel_id(raw: str) -> int | None:
    """Parse a raw Discord channel ID or mention (<#channel_id>)."""
    match = CHANNEL_ID_PATTERN.match(raw.strip())
    if not match:
        return None
    return int(match.group(1) or match.group(2))


def parse_user_id(raw: str) -> int | None:
    """Parse a raw Discord user ID or mention (<@user_id> / <@!user_id>)."""
    match = USER_ID_PATTERN.match(raw.strip())
    if not match:
        return None
    return int(match.group(1) or match.group(2))


def parse_role_id(raw: str) -> int | None:
    """Parse a raw Discord role ID or mention (<@&role_id>)."""
    match = ROLE_ID_PATTERN.match(raw.strip())
    if not match:
        return None
    return int(match.group(1) or match.group(2))


def normalize_permission_name(raw: str) -> str:
    return re.sub(r"[\s\-]+", "_", (raw or "").strip().lower())


def resolve_role(
    guild: discord.Guild, target: str
) -> tuple[discord.Role | None, dict | None]:
    """Resolve a role mention (<@&id>), ID, '@everyone', or role name."""
    raw = (target or "").strip()
    if not raw:
        return None, {"ok": False, "error": "missing_role", "message": "Chưa cung cấp role cần xử lý."}

    if raw.lower() in ("@everyone", "everyone"):
        return guild.default_role, None

    role_id = parse_role_id(raw)
    if role_id is not None:
        role = guild.get_role(role_id)
        if role is None:
            return None, {
                "ok": False,
                "error": "role_not_found",
                "message": f"Không tìm thấy role có ID {role_id} trong server.",
            }
        return role, None

    query = raw.lstrip("@").strip().lower()
    if not query:
        return None, {"ok": False, "error": "invalid_role", "message": "Tên role không hợp lệ."}

    exact = [r for r in guild.roles if r.name.lower() == query]
    partial = [r for r in guild.roles if query in r.name.lower()]
    matches = exact if exact else partial
    if not matches:
        return None, {
            "ok": False,
            "error": "role_not_found",
            "message": f"Không tìm thấy role khớp với '{raw}'. Hãy thử tag @role hoặc nhập role ID.",
        }
    if len(matches) > 1:
        return None, {
            "ok": False,
            "error": "ambiguous_role",
            "message": "Có nhiều role khớp tên. Hãy yêu cầu người dùng nêu rõ bằng @role hoặc role ID.",
            "candidates": [{"id": str(r.id), "name": r.name, "position": r.position} for r in matches[:5]],
        }
    return matches[0], None


def resolve_guild_channel(
    guild: discord.Guild, target: str, *, categories_only: bool = False
) -> tuple[discord.abc.GuildChannel | None, dict | None]:
    """Resolve a channel mention (<#id>), ID, or name within a guild."""
    raw = (target or "").strip()
    if not raw:
        return None, {"ok": False, "error": "missing_channel", "message": "Chưa cung cấp tên hoặc ID kênh."}

    pool = list(guild.categories if categories_only else guild.channels)
    ch_id = parse_channel_id(raw)
    if ch_id is not None:
        for ch in pool:
            if ch.id == ch_id:
                return ch, None
        return None, {
            "ok": False,
            "error": "channel_not_found",
            "message": f"Không tìm thấy {'category' if categories_only else 'kênh'} có ID {ch_id}.",
        }

    query = raw.lstrip("#").strip().lower()
    if not query:
        return None, {"ok": False, "error": "invalid_channel", "message": "Tên kênh không hợp lệ."}

    exact = [ch for ch in pool if ch.name.lower() == query]
    partial = [ch for ch in pool if query in ch.name.lower()]
    matches = exact if exact else partial
    if not matches:
        return None, {
            "ok": False,
            "error": "channel_not_found",
            "message": f"Không tìm thấy {'category' if categories_only else 'kênh'} khớp với '{raw}'.",
        }
    if len(matches) > 1:
        return None, {
            "ok": False,
            "error": "ambiguous_channel",
            "message": "Có nhiều kênh khớp tên. Hãy yêu cầu người dùng nêu rõ bằng #kênh hoặc channel ID.",
            "candidates": [
                {"id": str(ch.id), "name": ch.name, "type": str(ch.type)}
                for ch in matches[:5]
            ],
        }
    return matches[0], None


def parse_optional_bool(value: object) -> tuple[bool | None, bool]:
    """Parse an optional boolean tool argument.
    Returns (parsed_bool, is_valid). If value is None, returns (None, True).
    """
    if value is None:
        return None, True
    if isinstance(value, bool):
        return value, True
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True, True
        if lowered in ("false", "0", "no", "off"):
            return False, True
    return None, False


def member_has_channel_permission(
    guild: discord.Guild,
    channel: discord.abc.GuildChannel | discord.Thread,
    member: discord.Member,
    perm_attr: str,
) -> bool:
    """Return True if member is owner, admin, or holds perm_attr in channel."""
    if member.id == guild.owner_id or member.guild_permissions.administrator:
        return True
    if hasattr(channel, "permissions_for"):
        return bool(getattr(channel.permissions_for(member), perm_attr, False))
    return bool(getattr(member.guild_permissions, perm_attr, False))


def member_has_channel_manage_permissions(
    guild: discord.Guild, channel: discord.abc.GuildChannel, member: discord.Member
) -> bool:
    if member.id == guild.owner_id or member.guild_permissions.administrator:
        return True
    ch_perms = channel.permissions_for(member)
    return bool(ch_perms.manage_permissions or member.guild_permissions.manage_roles)


async def resolve_permission_target(
    guild: discord.Guild, target: str
) -> tuple[discord.Role | discord.Member | None, dict | None]:
    """Resolve a role or member for channel permission overwrites.
    Defaults to @everyone when target is blank.
    """
    raw = (target or "").strip()
    if not raw or raw.lower() in ("@everyone", "everyone"):
        return guild.default_role, None

    if ROLE_ID_PATTERN.match(raw):
        return resolve_role(guild, raw)
    if USER_ID_PATTERN.match(raw) and not raw.isdigit():
        return await resolve_member(guild, raw)

    role, role_err = resolve_role(guild, raw)
    if role is not None:
        return role, None
    if role_err is not None and role_err.get("error") == "ambiguous_role":
        return None, role_err

    member, member_err = await resolve_member(guild, raw)
    if member is not None:
        return member, None
    if member_err is not None and member_err.get("error") == "ambiguous_target":
        return None, member_err

    return None, {
        "ok": False,
        "error": "target_not_found",
        "message": f"Không tìm thấy role hoặc thành viên khớp với '{raw}'. Hãy thử tag @role, @user hoặc nhập ID.",
    }


def member_has_guild_permission(
    guild: discord.Guild, actor: discord.Member, perm_attr: str
) -> bool:
    """Return True if actor is guild owner, administrator, or holds perm_attr."""
    if actor.id == guild.owner_id:
        return True
    perms = actor.guild_permissions
    return bool(perms.administrator or getattr(perms, perm_attr, False))


def check_caller_tool_permission(
    guild: discord.Guild, actor: discord.Member, tool_name: str
) -> dict | None:
    """Return an error dict if actor lacks the Discord permission required for a
    moderation tool, or None if permitted (or if the tool is read-only).
    """
    requirement = MODERATION_TOOL_PERMISSIONS.get(tool_name)
    if requirement is None:
        return None
    perm_attr, perm_label = requirement
    if member_has_guild_permission(guild, actor, perm_attr):
        return None
    action_label = MODERATION_TOOL_LABELS.get(tool_name, tool_name)
    return {
        "ok": False,
        "error": "actor_missing_permission",
        "tool": tool_name,
        "required_permission": perm_label,
        "message": (
            f"Bạn ({actor.display_name}) không đủ quyền để {action_label} "
            f"(cần quyền **{perm_label}** hoặc **Administrator**)."
        ),
    }


def build_caller_permission_context(guild: discord.Guild, actor: discord.Member) -> str:
    """Build a compact snapshot of the caller's moderator permissions for Gemini.
    Used for visibility only; hard enforcement happens in Python before tool execution.
    """
    if actor.id == guild.owner_id:
        return f"[Người gọi: {actor.display_name} | Chủ server (đủ mọi quyền mod)]"
    if actor.guild_permissions.administrator:
        return f"[Người gọi: {actor.display_name} | Administrator (đủ mọi quyền mod)]"

    allowed = [
        label for attr, label in MODERATION_PERMISSIONS
        if getattr(actor.guild_permissions, attr, False)
    ]
    missing = [
        label for attr, label in MODERATION_PERMISSIONS
        if not getattr(actor.guild_permissions, attr, False)
    ]
    allowed_str = ", ".join(allowed) if allowed else "Không có"
    missing_str = ", ".join(missing) if missing else "Không có"
    return (
        f"[Người gọi: {actor.display_name} | Quyền mod hiện có: {allowed_str} | "
        f"Quyền mod đang thiếu: {missing_str}]"
    )


def check_actor_and_bot_permission(
    guild: discord.Guild,
    actor: discord.Member,
    perm_attr: str,
    perm_label: str,
) -> dict | None:
    if not member_has_guild_permission(guild, actor, perm_attr):
        return {
            "ok": False,
            "error": "actor_missing_permission",
            "required_permission": perm_label,
            "message": f"Người yêu cầu ({actor.display_name}) không có quyền {perm_label}.",
        }

    bot_member = guild.me
    if bot_member is None:
        return {
            "ok": False,
            "error": "bot_member_unavailable",
            "message": "Không xác định được quyền hiện tại của bot trong server.",
        }

    if not member_has_guild_permission(guild, bot_member, perm_attr):
        return {
            "ok": False,
            "error": "bot_missing_permission",
            "message": f"Bot MQAI không có quyền {perm_label} trong server này.",
        }
    return None


def check_role_hierarchy(
    guild: discord.Guild,
    actor: discord.Member,
    role: discord.Role,
    *,
    allow_default: bool = False,
    forbid_managed: bool = False,
) -> dict | None:
    if role.is_default() and not allow_default:
        return {"ok": False, "error": "default_role_forbidden", "message": "Không thể thực hiện thao tác này lên role @everyone."}

    if role.managed and forbid_managed:
        return {"ok": False, "error": "managed_role", "message": f"Role '{role.name}' do hệ thống/tích hợp quản lý nên không thể gán hoặc gỡ thủ công."}

    if role.is_default():
        return None

    bot_member = guild.me
    if bot_member is None:
        return {"ok": False, "error": "bot_member_unavailable", "message": "Không xác định được quyền hiện tại của bot trong server."}

    if actor.id != guild.owner_id and actor.top_role <= role:
        return {
            "ok": False,
            "error": "actor_role_too_low",
            "message": f"Role của bạn phải cao hơn role '{role.name}' để thực hiện thao tác này.",
        }

    if bot_member.top_role <= role:
        return {
            "ok": False,
            "error": "bot_role_too_low",
            "message": f"Role của bot phải cao hơn role '{role.name}' để thực hiện thao tác này.",
        }
    return None


def format_audit_reason(author: discord.abc.User, reason: str) -> str:
    clean_reason = (reason or "").strip() or "Không nêu lý do"
    full = f"[MQAI bởi {author}] {clean_reason}"
    if len(full) > AUDIT_REASON_MAX_LEN:
        return full[: AUDIT_REASON_MAX_LEN - 3] + "..."
    return full


async def resolve_member(
    guild: discord.Guild, target: str
) -> tuple[discord.Member | None, dict | None]:
    """Resolve a target string (mention, ID, username, display name) to a guild Member.
    Returns (member, None) on success or (None, error_dict) on failure/ambiguity.
    """
    raw = (target or "").strip()
    if not raw:
        return None, {"ok": False, "error": "missing_target", "message": "Chưa cung cấp thành viên cần xử lý."}

    user_id = parse_user_id(raw)
    if user_id is not None:
        member = guild.get_member(user_id)
        if member is None:
            try:
                member = await guild.fetch_member(user_id)
            except discord.NotFound:
                return None, {
                    "ok": False,
                    "error": "not_found",
                    "message": f"Không tìm thấy thành viên có ID {user_id} trong server.",
                }
            except discord.HTTPException as err:
                return None, {
                    "ok": False,
                    "error": "fetch_failed",
                    "message": f"Không thể tra cứu thành viên ID {user_id}: {err}",
                }
        return member, None

    query = raw.lstrip("@").strip().lower()
    if not query:
        return None, {"ok": False, "error": "invalid_target", "message": "Tên thành viên không hợp lệ."}

    exact_matches: list[discord.Member] = []
    partial_matches: list[discord.Member] = []
    for member in guild.members:
        candidates = [
            member.name.lower(),
            member.display_name.lower(),
            (member.global_name or "").lower(),
        ]
        if query in candidates:
            exact_matches.append(member)
        elif any(query in c for c in candidates if c):
            partial_matches.append(member)

    matches = exact_matches if exact_matches else partial_matches
    if not matches:
        return None, {
            "ok": False,
            "error": "not_found",
            "message": f"Không tìm thấy thành viên khớp với '{raw}'. Hãy thử tag @user hoặc nhập user ID.",
        }
    if len(matches) > 1:
        return None, {
            "ok": False,
            "error": "ambiguous_target",
            "message": "Có nhiều thành viên khớp tên. Hãy yêu cầu người dùng nêu rõ bằng @mention hoặc user ID.",
            "candidates": [
                {"id": str(m.id), "username": m.name, "display_name": m.display_name}
                for m in matches[:5]
            ],
        }
    return matches[0], None


def check_moderation_eligibility(
    guild: discord.Guild,
    actor: discord.Member,
    target: discord.Member,
    perm_attr: str,
    perm_label: str,
) -> dict | None:
    """Validate actor perms, bot perms, owner/self protections, and role hierarchy.
    Returns None if action is permitted, or an error dict describing why it is blocked.
    """
    if not member_has_guild_permission(guild, actor, perm_attr):
        return {
            "ok": False,
            "error": "actor_missing_permission",
            "required_permission": perm_label,
            "message": f"Người yêu cầu ({actor.display_name}) không có quyền {perm_label}.",
        }

    bot_member = guild.me
    if bot_member is None:
        return {
            "ok": False,
            "error": "bot_member_unavailable",
            "message": "Không xác định được quyền hiện tại của bot trong server.",
        }

    if not member_has_guild_permission(guild, bot_member, perm_attr):
        return {
            "ok": False,
            "error": "bot_missing_permission",
            "message": f"Bot MQAI không có quyền {perm_label} trong server này.",
        }

    if target.id == bot_member.id:
        return {"ok": False, "error": "cannot_target_self", "message": "Không thể thực hiện hành động lên chính bot."}

    if target.id == actor.id:
        return {"ok": False, "error": "cannot_target_caller", "message": "Bạn không thể tự áp dụng hành động này lên chính mình."}

    if target.id == guild.owner_id:
        return {"ok": False, "error": "cannot_target_owner", "message": "Không thể thực hiện hành động lên chủ server."}

    if actor.id != guild.owner_id and actor.top_role <= target.top_role:
        return {
            "ok": False,
            "error": "actor_role_too_low",
            "message": f"Role của bạn không cao hơn {target.display_name} nên không thể thực hiện.",
        }

    if bot_member.top_role <= target.top_role:
        return {
            "ok": False,
            "error": "bot_role_too_low",
            "message": f"Role của bot không cao hơn {target.display_name} nên không thể thực hiện.",
        }

    return None


def load_ai_channels(file_path: Path = AI_CHANNELS_FILE) -> dict[str, set[int]]:
    """Load mapping of guild_id (str) -> set of AI channel IDs (int)."""
    if not file_path.exists():
        return {}
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            logger.warning("Cấu trúc file %s không hợp lệ (cần JSON object). Bắt đầu với dữ liệu rỗng.", file_path.name)
            return {}
        result: dict[str, set[int]] = {}
        for guild_id, channels in data.items():
            if not isinstance(channels, list):
                continue
            parsed_ids: set[int] = set()
            for ch_id in channels:
                try:
                    parsed_ids.add(int(ch_id))
                except (TypeError, ValueError):
                    continue
            if parsed_ids:
                result[str(guild_id)] = parsed_ids
        return result
    except (json.JSONDecodeError, OSError) as err:
        logger.warning("Không thể đọc file %s (%s). Bắt đầu với dữ liệu rỗng.", file_path.name, err)
        return {}


def save_ai_channels(channels_map: dict[str, set[int]], file_path: Path = AI_CHANNELS_FILE) -> None:
    """Persist AI channel mapping to JSON atomically."""
    serializable = {
        guild_id: sorted(ch_ids)
        for guild_id, ch_ids in channels_map.items()
        if ch_ids
    }
    tmp_path = file_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, file_path)


def extract_prompt(content: str, bot_id: int) -> str | None:
    """Return cleaned prompt if the message triggers MQAI, empty string if
    triggered with no content, or None if the message should be ignored.
    """
    mention_pattern = re.compile(rf"<@!?{bot_id}>")
    has_mention = bool(mention_pattern.search(content))

    if has_mention:
        # Strip leading mention along with optional trailing comma/colon.
        cleaned = re.sub(rf"^\s*<@!?{bot_id}>\s*[,:]?\s*", "", content)
        # Strip any other direct mentions of the bot in the message.
        cleaned = mention_pattern.sub("", cleaned)
        # Collapse extra spaces/tabs introduced by removing inline mentions
        # while preserving intentional line breaks.
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\n[ \t]+", "\n", cleaned)
        return cleaned.strip()

    prefix_match = PREFIX_PATTERN.match(content)
    if prefix_match:
        return content[prefix_match.end():].strip()

    return None


def truncate_for_discord(text: str, max_length: int = DISCORD_MAX_LENGTH) -> str:
    if len(text) <= max_length:
        return text
    return text[: max_length - 3].rstrip() + "..."


def build_server_tools() -> list[types.Tool]:
    declarations = [
        types.FunctionDeclaration(
            name="get_server_info",
            description=(
                "Lấy thông tin tổng quan thực tế của server Discord hiện tại "
                "(tên server, chủ server, tổng thành viên, số người dùng thật, số bot, "
                "số kênh text/voice/category, số role, cấp độ boost, ngày tạo)."
            ),
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="list_channels",
            description="Liệt kê các kênh (text, voice, category) hiện có trong server.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="list_roles",
            description="Liệt kê các vai trò (roles) trong server và số lượng thành viên của mỗi role.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="list_members",
            description="Tìm kiếm hoặc liệt kê thành viên trong server theo tên hoặc user ID.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Từ khóa tên/username/ID (để trống để lấy danh sách đầu tiên).",
                    ),
                },
            ),
        ),
        types.FunctionDeclaration(
            name="kick_member",
            description="Kick (đuổi) một thành viên khỏi server Discord hiện tại.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "target": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<@id>), user ID, username hoặc display name của thành viên.",
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Lý do kick (tùy chọn).",
                    ),
                },
                required=["target"],
            ),
        ),
        types.FunctionDeclaration(
            name="ban_member",
            description="Ban (cấm) một thành viên khỏi server Discord hiện tại.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "target": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<@id>), user ID, username hoặc display name của thành viên.",
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Lý do ban (tùy chọn).",
                    ),
                    "delete_message_days": types.Schema(
                        type=types.Type.INTEGER,
                        description="Số ngày tin nhắn gần đây cần xóa (0 đến 7, mặc định 0).",
                    ),
                },
                required=["target"],
            ),
        ),
        types.FunctionDeclaration(
            name="timeout_member",
            description=(
                "Timeout (tạm khóa chat/voice) một thành viên trong server. "
                "Đặt duration_minutes = 0 để gỡ timeout."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "target": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<@id>), user ID, username hoặc display name của thành viên.",
                    ),
                    "duration_minutes": types.Schema(
                        type=types.Type.INTEGER,
                        description="Số phút timeout (1 đến 40320; hoặc 0 để gỡ timeout).",
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Lý do timeout (tùy chọn).",
                    ),
                },
                required=["target", "duration_minutes"],
            ),
        ),
        types.FunctionDeclaration(
            name="assign_role",
            description="Thêm (gán) một role cho thành viên trong server.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "target": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<@id>), user ID, username hoặc display name của thành viên.",
                    ),
                    "role": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<@&id>), role ID hoặc tên role cần thêm.",
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Lý do thêm role (tùy chọn).",
                    ),
                },
                required=["target", "role"],
            ),
        ),
        types.FunctionDeclaration(
            name="remove_role",
            description="Gỡ (xóa) một role khỏi thành viên trong server.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "target": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<@id>), user ID, username hoặc display name của thành viên.",
                    ),
                    "role": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<@&id>), role ID hoặc tên role cần gỡ.",
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Lý do gỡ role (tùy chọn).",
                    ),
                },
                required=["target", "role"],
            ),
        ),
        types.FunctionDeclaration(
            name="get_role_permissions",
            description="Đọc danh sách các quyền (permissions) hiện đang bật của một role trong server.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "role": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<@&id>), role ID, '@everyone' hoặc tên role.",
                    ),
                },
                required=["role"],
            ),
        ),
        types.FunctionDeclaration(
            name="edit_role_permissions",
            description=(
                "Chỉnh sửa permission của một role bằng cách bật (grant) hoặc tắt (revoke) "
                "các tên quyền chuẩn của Discord (ví dụ: send_messages, manage_messages, "
                "view_channel, manage_channels, manage_roles, kick_members, ban_members, "
                "moderate_members, mention_everyone, attach_files, embed_links, connect, speak)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "role": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<@&id>), role ID, '@everyone' hoặc tên role.",
                    ),
                    "grant": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Danh sách tên permission cần BẬT (True).",
                    ),
                    "revoke": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Danh sách tên permission cần TẮT (False).",
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Lý do chỉnh sửa permission (tùy chọn).",
                    ),
                },
                required=["role"],
            ),
        ),
        types.FunctionDeclaration(
            name="move_role_position",
            description=(
                "Thay đổi thứ hạng (position) của một role trong server. "
                "Số position lớn hơn nghĩa là xếp cao hơn (@everyone = 0)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "role": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<@&id>), role ID hoặc tên role.",
                    ),
                    "position": types.Schema(
                        type=types.Type.INTEGER,
                        description="Vị trí thứ hạng mới (tối thiểu 1, phải thấp hơn role cao nhất của bot và người gọi).",
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Lý do đổi thứ hạng (tùy chọn).",
                    ),
                },
                required=["role", "position"],
            ),
        ),
        types.FunctionDeclaration(
            name="create_channel",
            description="Tạo kênh mới (text, voice hoặc category) trong server.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "name": types.Schema(
                        type=types.Type.STRING,
                        description="Tên kênh muốn tạo.",
                    ),
                    "channel_type": types.Schema(
                        type=types.Type.STRING,
                        description="Loại kênh: 'text' (mặc định), 'voice' hoặc 'category'.",
                    ),
                    "category": types.Schema(
                        type=types.Type.STRING,
                        description="Tên hoặc ID category cha (tùy chọn, chỉ dùng cho kênh text/voice).",
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Lý do tạo kênh (tùy chọn).",
                    ),
                },
                required=["name"],
            ),
        ),
        types.FunctionDeclaration(
            name="edit_channel",
            description=(
                "Chỉnh sửa một kênh trong server: đổi tên kênh, bật/tắt/đặt slowmode (chế độ chậm, 0-21600 giây), "
                "bật/tắt chế độ nội dung nhạy cảm / giới hạn tuổi (NSFW), hoặc chỉnh quyền hiển thị nội dung kênh "
                "(view_channel) cho @everyone, một role, hoặc một thành viên."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "channel": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<#id>), channel ID hoặc tên kênh cần chỉnh sửa.",
                    ),
                    "name": types.Schema(
                        type=types.Type.STRING,
                        description="Tên kênh mới (tùy chọn).",
                    ),
                    "slowmode_delay": types.Schema(
                        type=types.Type.INTEGER,
                        description="Số giây slowmode (0 đến 21600; đặt 0 để tắt). Chỉ hỗ trợ text/voice/stage/forum.",
                    ),
                    "nsfw": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="Bật (true) hoặc tắt (false) chế độ giới hạn tuổi / nội dung nhạy cảm (NSFW).",
                    ),
                    "visible": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="Quyền xem/hiển thị nội dung kênh (true = cho xem, false = ẩn) áp dụng lên visibility_target.",
                    ),
                    "visibility_target": types.Schema(
                        type=types.Type.STRING,
                        description="Đối tượng áp dụng visible: '@everyone' (mặc định), mention/ID/tên role, hoặc mention/ID/tên thành viên.",
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Lý do chỉnh sửa kênh (tùy chọn).",
                    ),
                },
                required=["channel"],
            ),
        ),
        types.FunctionDeclaration(
            name="delete_channel",
            description="Xóa một kênh (text, voice hoặc category) khỏi server.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "channel": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<#id>), channel ID hoặc tên kênh cần xóa.",
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Lý do xóa kênh (tùy chọn).",
                    ),
                },
                required=["channel"],
            ),
        ),
        types.FunctionDeclaration(
            name="purge_messages",
            description=(
                "Xóa N tin nhắn gần nhất trong kênh hiện tại (hoặc kênh chỉ định). "
                "Khi thực hiện trong cùng kênh, bot sẽ xóa N tin nhắn trước tin nhắn ra lệnh đồng thời xóa cả chính tin nhắn ra lệnh (tổng cộng N+1 tin nhắn). "
                "Yêu cầu người gọi có quyền Manage Messages."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "amount": types.Schema(
                        type=types.Type.INTEGER,
                        description="Số lượng tin nhắn gần nhất cần xóa (1 đến 100).",
                    ),
                    "channel": types.Schema(
                        type=types.Type.STRING,
                        description="Mention (<#id>), channel ID hoặc tên kênh cần xóa tin nhắn (để trống = kênh hiện tại).",
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Lý do xóa tin nhắn (tùy chọn).",
                    ),
                },
                required=["amount"],
            ),
        ),
    ]
    return [types.Tool(function_declarations=declarations)]


def build_generate_config(
    model: str, max_output_tokens: int, *, include_server_tools: bool = False
) -> types.GenerateContentConfig:
    kwargs: dict = {
        "system_instruction": SYSTEM_INSTRUCTION,
        "max_output_tokens": max_output_tokens,
    }
    normalized_model = model.lower()
    if normalized_model.startswith("gemini-2.5-flash"):
        # Gemini 2.5 Flash enables thinking by default, which can consume
        # max_output_tokens and cause empty or truncated replies.
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    elif normalized_model.startswith("gemini-3.5-flash-lite") and hasattr(types, "ThinkingLevel"):
        # gemini-3.5-flash-lite rejects thinking_budget=0 with 400 INVALID_ARGUMENT.
        # Use thinking_level=MINIMAL (its lowest/default level) instead.
        kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.MINIMAL
        )
    if include_server_tools:
        kwargs["tools"] = build_server_tools()
        kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
    return types.GenerateContentConfig(**kwargs)


# ---------------------------------------------------------------------------
# Bot Client
# ---------------------------------------------------------------------------
class MQAIBot(commands.Bot):
    def __init__(self, config: Config, ai_channels_file: Path = AI_CHANNELS_FILE) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        super().__init__(command_prefix=COMMAND_PREFIX, intents=intents, help_command=None)

        self.config = config
        self.ai_channels_file = ai_channels_file
        self.genai_client = genai.Client(api_key=config.gemini_api_key)
        self.generate_config = build_generate_config(
            model=config.gemini_model,
            max_output_tokens=config.max_output_tokens,
            include_server_tools=False,
        )
        self.guild_generate_config = build_generate_config(
            model=config.gemini_model,
            max_output_tokens=config.max_output_tokens,
            include_server_tools=True,
        )
        self.ai_channels: dict[str, set[int]] = load_ai_channels(self.ai_channels_file)
        # Lưu ngữ cảnh ngắn hạn theo (channel_id, user_id) để tránh lẫn người gọi/quyền mod.
        self._context_memory: dict[tuple[int, int], deque[_ContextEntry]] = {}

    def is_ai_channel(self, guild_id: int | None, channel_id: int) -> bool:
        if guild_id is None:
            return False
        return channel_id in self.ai_channels.get(str(guild_id), set())

    def add_ai_channel(self, guild_id: int, channel_id: int) -> bool:
        """Add channel to guild's AI channels. Returns False if already present."""
        key = str(guild_id)
        guild_channels = self.ai_channels.setdefault(key, set())
        if channel_id in guild_channels:
            return False
        guild_channels.add(channel_id)
        save_ai_channels(self.ai_channels, self.ai_channels_file)
        return True

    def remove_ai_channel(self, guild_id: int, channel_id: int) -> bool:
        """Remove channel from guild's AI channels. Returns False if not present."""
        key = str(guild_id)
        guild_channels = self.ai_channels.get(key)
        if not guild_channels or channel_id not in guild_channels:
            return False
        guild_channels.remove(channel_id)
        if not guild_channels:
            del self.ai_channels[key]
        save_ai_channels(self.ai_channels, self.ai_channels_file)
        return True

    def _get_context_contents(self, channel_id: int, user_id: int) -> list[types.Content]:
        key = (channel_id, user_id)
        entries = self._context_memory.get(key)
        if not entries:
            return []
        cutoff = time.monotonic() - self.config.context_ttl_seconds
        while entries and entries[0].timestamp < cutoff:
            entries.popleft()
        if not entries:
            self._context_memory.pop(key, None)
            return []
        return [
            types.Content(role=item.role, parts=[types.Part.from_text(text=item.text)])
            for item in entries
        ]

    def _append_context_turn(
        self, channel_id: int, user_id: int, user_text: str, model_text: str
    ) -> None:
        max_entries = max(2, self.config.max_context_turns * 2)
        key = (channel_id, user_id)
        entries = self._context_memory.get(key)
        if entries is None:
            entries = deque(maxlen=max_entries)
            self._context_memory[key] = entries
        now = time.monotonic()
        compact_user = _compact_context_text(user_text, self.config.context_entry_max_chars)
        compact_model = _compact_context_text(model_text, self.config.context_entry_max_chars)
        if compact_user and compact_model:
            entries.append(_ContextEntry(role="user", text=compact_user, timestamp=now))
            entries.append(_ContextEntry(role="model", text=compact_model, timestamp=now))

    def clear_context(self, channel_id: int, user_id: int) -> bool:
        return self._context_memory.pop((channel_id, user_id), None) is not None

    async def on_ready(self) -> None:
        total_channels = sum(len(chs) for chs in self.ai_channels.values())
        logger.info(
            "MQAI đã sẵn sàng! Đăng nhập với tên: %s (ID: %s) | Model: %s | "
            "MAX_OUTPUT_TOKENS=%d | MAX_INPUT_CHARS=%d | CTX=%d turns/%ds | Prefix: %s | AI channels: %d",
            self.user,
            self.user.id if self.user else "N/A",
            self.config.gemini_model,
            self.config.max_output_tokens,
            self.config.max_input_chars,
            self.config.max_context_turns,
            self.config.context_ttl_seconds,
            COMMAND_PREFIX,
            total_channels,
        )

    async def on_command_error(self, ctx: commands.Context, error: commands.CommandError) -> None:
        if isinstance(error, commands.CommandNotFound):
            return
        if isinstance(error, commands.MissingPermissions):
            await self.safe_reply(ctx.message, "Bạn cần quyền **Manage Channels** để sử dụng lệnh này.")
            return
        if isinstance(error, commands.NoPrivateMessage):
            await self.safe_reply(ctx.message, "Lệnh này chỉ có thể sử dụng trong server.")
            return
        if isinstance(error, commands.MissingRequiredArgument):
            cmd_name = ctx.command.name if ctx.command else "add"
            await self.safe_reply(
                ctx.message,
                f"Cách dùng: `{COMMAND_PREFIX}{cmd_name} <channel_id>` hoặc `{COMMAND_PREFIX}{cmd_name} <#channel>`.",
            )
            return
        logger.error("Lỗi khi chạy lệnh %r: %s", getattr(ctx.command, "name", None), error)
        await self.safe_reply(ctx.message, "Đã xảy ra lỗi khi thực hiện lệnh. Vui lòng thử lại sau.")

    async def close(self) -> None:
        try:
            aio_client = getattr(self.genai_client, "aio", None)
            if aio_client is not None and hasattr(aio_client, "aclose"):
                await aio_client.aclose()
            elif hasattr(self.genai_client, "close"):
                self.genai_client.close()
        except Exception:
            logger.debug("Lỗi nhỏ khi đóng Gemini client.", exc_info=True)
        await super().close()

    # ------------------------------------------------------------------
    # AI Server Data & Moderation Tools
    # ------------------------------------------------------------------
    def _tool_get_server_info(self, guild: discord.Guild) -> dict:
        cached_members = guild.members
        bot_count = sum(1 for m in cached_members if m.bot) if cached_members else None
        human_count = (len(cached_members) - bot_count) if bot_count is not None else None
        owner_name = str(guild.owner) if guild.owner else f"ID {guild.owner_id}"
        return {
            "ok": True,
            "server_name": guild.name,
            "server_id": str(guild.id),
            "owner": owner_name,
            "created_at": guild.created_at.strftime("%Y-%m-%d"),
            "total_members": guild.member_count,
            "human_members": human_count,
            "bot_members": bot_count,
            "total_channels": len(guild.channels),
            "text_channels": len(guild.text_channels),
            "voice_channels": len(guild.voice_channels),
            "categories": len(guild.categories),
            "total_roles": max(0, len(guild.roles) - 1),  # Exclude @everyone
            "boost_level": guild.premium_tier,
            "boost_count": guild.premium_subscription_count or 0,
        }

    def _tool_list_channels(self, guild: discord.Guild) -> dict:
        channels = [
            {
                "id": str(ch.id),
                "name": ch.name,
                "type": str(ch.type),
            }
            for ch in guild.channels[:MAX_LIST_ITEMS]
        ]
        return {
            "ok": True,
            "total_channels": len(guild.channels),
            "shown": len(channels),
            "channels": channels,
        }

    def _tool_list_roles(self, guild: discord.Guild) -> dict:
        roles = [r for r in reversed(guild.roles) if not r.is_default()]
        shown_roles = [
            {
                "id": str(r.id),
                "name": r.name,
                "position": r.position,
                "member_count": len(r.members),
            }
            for r in roles[:MAX_LIST_ITEMS]
        ]
        return {
            "ok": True,
            "total_roles": len(roles),
            "shown": len(shown_roles),
            "roles": shown_roles,
        }

    def _tool_list_members(self, guild: discord.Guild, query: str = "") -> dict:
        q = (query or "").lstrip("@").strip().lower()
        matches: list[discord.Member] = []
        for member in guild.members:
            if not q:
                matches.append(member)
            else:
                fields = [
                    str(member.id),
                    member.name.lower(),
                    member.display_name.lower(),
                    (member.global_name or "").lower(),
                ]
                if any(q in f for f in fields if f):
                    matches.append(member)
        shown = [
            {
                "id": str(m.id),
                "username": m.name,
                "display_name": m.display_name,
                "is_bot": m.bot,
                "joined_at": m.joined_at.strftime("%Y-%m-%d") if m.joined_at else None,
                "roles": [r.name for r in reversed(m.roles) if not r.is_default()][:5],
            }
            for m in matches[:MAX_MEMBER_RESULTS]
        ]
        return {
            "ok": True,
            "total_matches": len(matches),
            "shown": len(shown),
            "members": shown,
        }

    async def _tool_kick_member(
        self, guild: discord.Guild, actor: discord.Member, target: str, reason: str = ""
    ) -> dict:
        perm_err = check_actor_and_bot_permission(guild, actor, "kick_members", "Kick Members")
        if perm_err is not None:
            return perm_err

        member, err = await resolve_member(guild, target)
        if err is not None or member is None:
            return err or {"ok": False, "error": "not_found", "message": "Không tìm thấy thành viên."}

        denied = check_moderation_eligibility(guild, actor, member, "kick_members", "Kick Members")
        if denied is not None:
            logger.info("Từ chối kick %s trong %s (actor=%s): %s", member, guild.name, actor, denied["error"])
            return denied

        audit_reason = format_audit_reason(actor, reason)
        try:
            await member.kick(reason=audit_reason)
        except discord.Forbidden:
            return {"ok": False, "error": "forbidden", "message": "Bot không đủ quyền để kick thành viên này."}
        except discord.HTTPException as exc:
            logger.error("Lỗi HTTP khi kick %s: %s", member, exc)
            return {"ok": False, "error": "http_error", "message": f"Lỗi Discord khi kick: {exc}"}

        logger.info("AI kick: %s (%d) bị kick khỏi %s bởi %s | Lý do: %s", member, member.id, guild.name, actor, reason)
        return {
            "ok": True,
            "action": "kick",
            "target": f"{member.display_name} ({member.name})",
            "target_id": str(member.id),
            "reason": reason or "Không nêu lý do",
        }

    async def _tool_ban_member(
        self,
        guild: discord.Guild,
        actor: discord.Member,
        target: str,
        reason: str = "",
        delete_message_days: int = 0,
    ) -> dict:
        perm_err = check_actor_and_bot_permission(guild, actor, "ban_members", "Ban Members")
        if perm_err is not None:
            return perm_err

        member, err = await resolve_member(guild, target)
        if err is not None or member is None:
            return err or {"ok": False, "error": "not_found", "message": "Không tìm thấy thành viên."}

        denied = check_moderation_eligibility(guild, actor, member, "ban_members", "Ban Members")
        if denied is not None:
            logger.info("Từ chối ban %s trong %s (actor=%s): %s", member, guild.name, actor, denied["error"])
            return denied

        try:
            days = int(delete_message_days)
        except (TypeError, ValueError):
            days = 0
        days = max(0, min(7, days))

        audit_reason = format_audit_reason(actor, reason)
        try:
            await guild.ban(
                member,
                reason=audit_reason,
                delete_message_seconds=days * 86400,
            )
        except discord.Forbidden:
            return {"ok": False, "error": "forbidden", "message": "Bot không đủ quyền để ban thành viên này."}
        except discord.HTTPException as exc:
            logger.error("Lỗi HTTP khi ban %s: %s", member, exc)
            return {"ok": False, "error": "http_error", "message": f"Lỗi Discord khi ban: {exc}"}

        logger.info(
            "AI ban: %s (%d) bị ban khỏi %s bởi %s | Xóa %d ngày | Lý do: %s",
            member,
            member.id,
            guild.name,
            actor,
            days,
            reason,
        )
        return {
            "ok": True,
            "action": "ban",
            "target": f"{member.display_name} ({member.name})",
            "target_id": str(member.id),
            "delete_message_days": days,
            "reason": reason or "Không nêu lý do",
        }

    async def _tool_timeout_member(
        self,
        guild: discord.Guild,
        actor: discord.Member,
        target: str,
        duration_minutes: int,
        reason: str = "",
    ) -> dict:
        perm_err = check_actor_and_bot_permission(
            guild, actor, "moderate_members", "Moderate Members (Timeout)"
        )
        if perm_err is not None:
            return perm_err

        member, err = await resolve_member(guild, target)
        if err is not None or member is None:
            return err or {"ok": False, "error": "not_found", "message": "Không tìm thấy thành viên."}

        denied = check_moderation_eligibility(
            guild, actor, member, "moderate_members", "Moderate Members (Timeout)"
        )
        if denied is not None:
            logger.info("Từ chối timeout %s trong %s (actor=%s): %s", member, guild.name, actor, denied["error"])
            return denied

        try:
            minutes = int(duration_minutes)
        except (TypeError, ValueError):
            return {"ok": False, "error": "invalid_duration", "message": "Thời gian timeout không hợp lệ."}

        if minutes < 0 or minutes > MAX_TIMEOUT_MINUTES:
            return {
                "ok": False,
                "error": "invalid_duration",
                "message": f"Thời gian timeout phải từ 0 đến {MAX_TIMEOUT_MINUTES} phút (tối đa 28 ngày).",
            }

        audit_reason = format_audit_reason(actor, reason)
        until = None if minutes == 0 else timedelta(minutes=minutes)
        try:
            await member.timeout(until, reason=audit_reason)
        except discord.Forbidden:
            return {"ok": False, "error": "forbidden", "message": "Bot không đủ quyền để timeout thành viên này."}
        except discord.HTTPException as exc:
            logger.error("Lỗi HTTP khi timeout %s: %s", member, exc)
            return {"ok": False, "error": "http_error", "message": f"Lỗi Discord khi timeout: {exc}"}

        if minutes == 0:
            logger.info("AI untimeout: Đã gỡ timeout cho %s (%d) trong %s bởi %s", member, member.id, guild.name, actor)
            return {
                "ok": True,
                "action": "remove_timeout",
                "target": f"{member.display_name} ({member.name})",
                "target_id": str(member.id),
                "reason": reason or "Không nêu lý do",
            }

        logger.info(
            "AI timeout: %s (%d) bị timeout %d phút trong %s bởi %s | Lý do: %s",
            member,
            member.id,
            minutes,
            guild.name,
            actor,
            reason,
        )
        return {
            "ok": True,
            "action": "timeout",
            "target": f"{member.display_name} ({member.name})",
            "target_id": str(member.id),
            "duration_minutes": minutes,
            "reason": reason or "Không nêu lý do",
        }

    async def _tool_assign_role(
        self,
        guild: discord.Guild,
        actor: discord.Member,
        target: str,
        role_query: str,
        reason: str = "",
    ) -> dict:
        perm_err = check_actor_and_bot_permission(guild, actor, "manage_roles", "Manage Roles")
        if perm_err is not None:
            return perm_err

        member, m_err = await resolve_member(guild, target)
        if m_err is not None or member is None:
            return m_err or {"ok": False, "error": "not_found", "message": "Không tìm thấy thành viên."}

        role, r_err = resolve_role(guild, role_query)
        if r_err is not None or role is None:
            return r_err or {"ok": False, "error": "role_not_found", "message": "Không tìm thấy role."}

        hier_err = check_role_hierarchy(guild, actor, role, allow_default=False, forbid_managed=True)
        if hier_err is not None:
            logger.info("Từ chối gán role '%s' cho %s (actor=%s): %s", role.name, member, actor, hier_err["error"])
            return hier_err

        if role in member.roles:
            return {
                "ok": True,
                "action": "assign_role",
                "already_has": True,
                "target": f"{member.display_name} ({member.name})",
                "role": role.name,
                "message": f"{member.display_name} đã có role '{role.name}' rồi.",
            }

        audit_reason = format_audit_reason(actor, reason)
        try:
            await member.add_roles(role, reason=audit_reason)
        except discord.Forbidden:
            return {"ok": False, "error": "forbidden", "message": "Bot không đủ quyền để gán role này."}
        except discord.HTTPException as exc:
            logger.error("Lỗi HTTP khi gán role %s cho %s: %s", role.name, member, exc)
            return {"ok": False, "error": "http_error", "message": f"Lỗi Discord khi gán role: {exc}"}

        logger.info("AI assign_role: Đã thêm role '%s' cho %s bởi %s | Lý do: %s", role.name, member, actor, reason)
        return {
            "ok": True,
            "action": "assign_role",
            "target": f"{member.display_name} ({member.name})",
            "target_id": str(member.id),
            "role": role.name,
            "role_id": str(role.id),
            "reason": reason or "Không nêu lý do",
        }

    async def _tool_remove_role(
        self,
        guild: discord.Guild,
        actor: discord.Member,
        target: str,
        role_query: str,
        reason: str = "",
    ) -> dict:
        perm_err = check_actor_and_bot_permission(guild, actor, "manage_roles", "Manage Roles")
        if perm_err is not None:
            return perm_err

        member, m_err = await resolve_member(guild, target)
        if m_err is not None or member is None:
            return m_err or {"ok": False, "error": "not_found", "message": "Không tìm thấy thành viên."}

        role, r_err = resolve_role(guild, role_query)
        if r_err is not None or role is None:
            return r_err or {"ok": False, "error": "role_not_found", "message": "Không tìm thấy role."}

        hier_err = check_role_hierarchy(guild, actor, role, allow_default=False, forbid_managed=True)
        if hier_err is not None:
            logger.info("Từ chối gỡ role '%s' khỏi %s (actor=%s): %s", role.name, member, actor, hier_err["error"])
            return hier_err

        if role not in member.roles:
            return {
                "ok": True,
                "action": "remove_role",
                "already_removed": True,
                "target": f"{member.display_name} ({member.name})",
                "role": role.name,
                "message": f"{member.display_name} không có role '{role.name}'.",
            }

        audit_reason = format_audit_reason(actor, reason)
        try:
            await member.remove_roles(role, reason=audit_reason)
        except discord.Forbidden:
            return {"ok": False, "error": "forbidden", "message": "Bot không đủ quyền để gỡ role này."}
        except discord.HTTPException as exc:
            logger.error("Lỗi HTTP khi gỡ role %s khỏi %s: %s", role.name, member, exc)
            return {"ok": False, "error": "http_error", "message": f"Lỗi Discord khi gỡ role: {exc}"}

        logger.info("AI remove_role: Đã gỡ role '%s' khỏi %s bởi %s | Lý do: %s", role.name, member, actor, reason)
        return {
            "ok": True,
            "action": "remove_role",
            "target": f"{member.display_name} ({member.name})",
            "target_id": str(member.id),
            "role": role.name,
            "role_id": str(role.id),
            "reason": reason or "Không nêu lý do",
        }

    def _tool_get_role_permissions(self, guild: discord.Guild, role_query: str) -> dict:
        role, r_err = resolve_role(guild, role_query)
        if r_err is not None or role is None:
            return r_err or {"ok": False, "error": "role_not_found", "message": "Không tìm thấy role."}

        enabled = sorted(perm_name for perm_name, value in role.permissions if value)
        return {
            "ok": True,
            "role_name": role.name,
            "role_id": str(role.id),
            "position": role.position,
            "is_default": role.is_default(),
            "managed": role.managed,
            "member_count": len(role.members),
            "enabled_count": len(enabled),
            "enabled_permissions": enabled,
        }

    async def _tool_edit_role_permissions(
        self,
        guild: discord.Guild,
        actor: discord.Member,
        role_query: str,
        grant: list | None = None,
        revoke: list | None = None,
        reason: str = "",
    ) -> dict:
        perm_err = check_actor_and_bot_permission(guild, actor, "manage_roles", "Manage Roles")
        if perm_err is not None:
            return perm_err

        role, r_err = resolve_role(guild, role_query)
        if r_err is not None or role is None:
            return r_err or {"ok": False, "error": "role_not_found", "message": "Không tìm thấy role."}

        hier_err = check_role_hierarchy(guild, actor, role, allow_default=True, forbid_managed=False)
        if hier_err is not None:
            logger.info("Từ chối sửa perm role '%s' (actor=%s): %s", role.name, actor, hier_err["error"])
            return hier_err

        grant_list = [normalize_permission_name(str(p)) for p in (grant or []) if str(p).strip()]
        revoke_list = [normalize_permission_name(str(p)) for p in (revoke or []) if str(p).strip()]
        if not grant_list and not revoke_list:
            return {
                "ok": False,
                "error": "no_changes",
                "message": "Chưa cung cấp permission nào để bật (grant) hoặc tắt (revoke).",
            }

        invalid = [p for p in (*grant_list, *revoke_list) if p not in discord.Permissions.VALID_FLAGS]
        if invalid:
            return {
                "ok": False,
                "error": "invalid_permissions",
                "message": f"Tên permission không hợp lệ: {', '.join(invalid)}.",
            }

        # Prevent privilege escalation when granting permissions.
        bot_member = guild.me
        for flag in grant_list:
            if actor.id != guild.owner_id and not actor.guild_permissions.administrator and not getattr(actor.guild_permissions, flag, False):
                return {
                    "ok": False,
                    "error": "actor_missing_target_permission",
                    "message": f"Bạn không thể cấp quyền '{flag}' vì chính bạn chưa có quyền này.",
                }
            if bot_member is not None and not bot_member.guild_permissions.administrator and not getattr(bot_member.guild_permissions, flag, False):
                return {
                    "ok": False,
                    "error": "bot_missing_target_permission",
                    "message": f"Bot không thể cấp quyền '{flag}' vì chính bot chưa có quyền này.",
                }

        updates: dict[str, bool] = {}
        for flag in grant_list:
            updates[flag] = True
        for flag in revoke_list:
            updates[flag] = False

        new_perms = discord.Permissions(role.permissions.value)
        new_perms.update(**updates)
        audit_reason = format_audit_reason(actor, reason)
        try:
            await role.edit(permissions=new_perms, reason=audit_reason)
        except discord.Forbidden:
            return {"ok": False, "error": "forbidden", "message": "Bot không đủ quyền để chỉnh sửa role này."}
        except discord.HTTPException as exc:
            logger.error("Lỗi HTTP khi sửa permission role %s: %s", role.name, exc)
            return {"ok": False, "error": "http_error", "message": f"Lỗi Discord khi sửa role: {exc}"}

        logger.info(
            "AI edit_role_permissions: role='%s' | grant=%s | revoke=%s | bởi %s",
            role.name,
            grant_list,
            revoke_list,
            actor,
        )
        return {
            "ok": True,
            "action": "edit_role_permissions",
            "role_name": role.name,
            "role_id": str(role.id),
            "granted": grant_list,
            "revoked": revoke_list,
            "reason": reason or "Không nêu lý do",
        }

    async def _tool_move_role_position(
        self,
        guild: discord.Guild,
        actor: discord.Member,
        role_query: str,
        position: int,
        reason: str = "",
    ) -> dict:
        perm_err = check_actor_and_bot_permission(guild, actor, "manage_roles", "Manage Roles")
        if perm_err is not None:
            return perm_err

        role, r_err = resolve_role(guild, role_query)
        if r_err is not None or role is None:
            return r_err or {"ok": False, "error": "role_not_found", "message": "Không tìm thấy role."}

        hier_err = check_role_hierarchy(guild, actor, role, allow_default=False, forbid_managed=False)
        if hier_err is not None:
            return hier_err

        try:
            target_pos = int(position)
        except (TypeError, ValueError):
            return {"ok": False, "error": "invalid_position", "message": "Vị trí thứ hạng phải là số nguyên."}

        if target_pos < 1:
            return {"ok": False, "error": "invalid_position", "message": "Position phải lớn hơn hoặc bằng 1 (@everyone = 0)."}

        bot_member = guild.me
        max_bot_pos = (bot_member.top_role.position - 1) if bot_member else 0
        if target_pos > max_bot_pos:
            return {
                "ok": False,
                "error": "position_above_bot",
                "message": f"Không thể chuyển role lên vị trí {target_pos}. Vị trí tối đa bot được phép đặt là {max_bot_pos}.",
            }

        if actor.id != guild.owner_id:
            max_actor_pos = actor.top_role.position - 1
            if target_pos > max_actor_pos:
                return {
                    "ok": False,
                    "error": "position_above_actor",
                    "message": f"Không thể chuyển role lên vị trí {target_pos}. Vị trí tối đa bạn được phép đặt là {max_actor_pos}.",
                }

        old_pos = role.position
        audit_reason = format_audit_reason(actor, reason)
        try:
            await role.edit(position=target_pos, reason=audit_reason)
        except discord.Forbidden:
            return {"ok": False, "error": "forbidden", "message": "Bot không đủ quyền để đổi thứ hạng role này."}
        except discord.HTTPException as exc:
            logger.error("Lỗi HTTP khi đổi vị trí role %s: %s", role.name, exc)
            return {"ok": False, "error": "http_error", "message": f"Lỗi Discord khi đổi vị trí role: {exc}"}

        logger.info(
            "AI move_role_position: role='%s' %d -> %d bởi %s",
            role.name,
            old_pos,
            target_pos,
            actor,
        )
        return {
            "ok": True,
            "action": "move_role_position",
            "role_name": role.name,
            "role_id": str(role.id),
            "old_position": old_pos,
            "new_position": target_pos,
            "reason": reason or "Không nêu lý do",
        }

    async def _tool_create_channel(
        self,
        guild: discord.Guild,
        actor: discord.Member,
        name: str,
        channel_type: str = "text",
        category_query: str = "",
        reason: str = "",
    ) -> dict:
        perm_err = check_actor_and_bot_permission(guild, actor, "manage_channels", "Manage Channels")
        if perm_err is not None:
            return perm_err

        clean_name = (name or "").strip()
        if not clean_name:
            return {"ok": False, "error": "missing_name", "message": "Chưa cung cấp tên kênh cần tạo."}

        ch_type = (channel_type or "text").strip().lower()
        if ch_type not in ("text", "voice", "category"):
            return {
                "ok": False,
                "error": "invalid_channel_type",
                "message": "Loại kênh không hợp lệ. Chỉ hỗ trợ 'text', 'voice' hoặc 'category'.",
            }

        parent_category: discord.CategoryChannel | None = None
        if ch_type in ("text", "voice") and (category_query or "").strip():
            cat, cat_err = resolve_guild_channel(guild, category_query, categories_only=True)
            if cat_err is not None or not isinstance(cat, discord.CategoryChannel):
                return cat_err or {"ok": False, "error": "channel_not_found", "message": f"Không tìm thấy category '{category_query}'."}
            parent_category = cat

        audit_reason = format_audit_reason(actor, reason)
        try:
            if ch_type == "text":
                created = await guild.create_text_channel(clean_name, category=parent_category, reason=audit_reason)
            elif ch_type == "voice":
                created = await guild.create_voice_channel(clean_name, category=parent_category, reason=audit_reason)
            else:
                created = await guild.create_category(clean_name, reason=audit_reason)
        except discord.Forbidden:
            return {"ok": False, "error": "forbidden", "message": "Bot không đủ quyền để tạo kênh."}
        except discord.HTTPException as exc:
            logger.error("Lỗi HTTP khi tạo kênh '%s': %s", clean_name, exc)
            return {"ok": False, "error": "http_error", "message": f"Lỗi Discord khi tạo kênh: {exc}"}

        logger.info("AI create_channel: Đã tạo %s '%s' (%d) bởi %s", ch_type, created.name, created.id, actor)
        return {
            "ok": True,
            "action": "create_channel",
            "channel_name": created.name,
            "channel_id": str(created.id),
            "channel_type": ch_type,
            "category": parent_category.name if parent_category else None,
            "reason": reason or "Không nêu lý do",
        }

    async def _tool_edit_channel(
        self,
        guild: discord.Guild,
        actor: discord.Member,
        channel_query: str,
        name: str | None = None,
        slowmode_delay: object = None,
        nsfw: object = None,
        visible: object = None,
        visibility_target: str | None = None,
        reason: str = "",
    ) -> dict:
        perm_err = check_actor_and_bot_permission(guild, actor, "manage_channels", "Manage Channels")
        if perm_err is not None:
            return perm_err

        target_ch, ch_err = resolve_guild_channel(guild, channel_query)
        if ch_err is not None or target_ch is None:
            return ch_err or {"ok": False, "error": "channel_not_found", "message": "Không tìm thấy kênh."}

        has_name = name is not None
        has_slowmode = slowmode_delay is not None
        has_nsfw = nsfw is not None
        has_visible = visible is not None
        if not (has_name or has_slowmode or has_nsfw or has_visible):
            return {
                "ok": False,
                "error": "no_changes",
                "message": "Chưa cung cấp thuộc tính nào cần chỉnh sửa (name, slowmode_delay, nsfw hoặc visible).",
            }

        edit_kwargs: dict = {}
        changes: dict = {}

        if has_name:
            clean_name = str(name).strip()
            if not clean_name:
                return {"ok": False, "error": "invalid_name", "message": "Tên kênh mới không được để trống."}
            edit_kwargs["name"] = clean_name
            changes["name"] = {"old": target_ch.name, "new": clean_name}

        if has_slowmode:
            if isinstance(slowmode_delay, bool):
                return {"ok": False, "error": "invalid_slowmode", "message": "Giá trị slowmode phải là số nguyên (giây)."}
            try:
                delay_int = int(slowmode_delay)
            except (TypeError, ValueError):
                return {"ok": False, "error": "invalid_slowmode", "message": "Giá trị slowmode phải là số nguyên (giây)."}
            if isinstance(slowmode_delay, float) and not slowmode_delay.is_integer():
                return {"ok": False, "error": "invalid_slowmode", "message": "Giá trị slowmode phải là số nguyên (giây)."}
            if delay_int < 0 or delay_int > MAX_SLOWMODE_SECONDS:
                return {
                    "ok": False,
                    "error": "invalid_slowmode",
                    "message": f"Slowmode phải từ 0 đến {MAX_SLOWMODE_SECONDS} giây (tối đa 6 giờ).",
                }
            if not isinstance(target_ch, (discord.TextChannel, discord.VoiceChannel, discord.StageChannel, discord.ForumChannel)):
                return {
                    "ok": False,
                    "error": "unsupported_channel_type",
                    "message": f"Kênh '{target_ch.name}' (loại {target_ch.type}) không hỗ trợ slowmode.",
                }
            edit_kwargs["slowmode_delay"] = delay_int
            changes["slowmode_delay"] = {"old": getattr(target_ch, "slowmode_delay", 0), "new": delay_int}

        if has_nsfw:
            nsfw_bool, nsfw_ok = parse_optional_bool(nsfw)
            if not nsfw_ok or nsfw_bool is None:
                return {"ok": False, "error": "invalid_nsfw", "message": "Giá trị nsfw phải là true hoặc false."}
            if not isinstance(target_ch, (discord.TextChannel, discord.VoiceChannel, discord.StageChannel, discord.ForumChannel)):
                return {
                    "ok": False,
                    "error": "unsupported_channel_type",
                    "message": f"Kênh '{target_ch.name}' (loại {target_ch.type}) không hỗ trợ chế độ NSFW.",
                }
            edit_kwargs["nsfw"] = nsfw_bool
            changes["nsfw"] = {"old": bool(getattr(target_ch, "nsfw", False)), "new": nsfw_bool}

        vis_bool: bool | None = None
        vis_target: discord.Role | discord.Member | None = None
        if has_visible:
            vis_bool, vis_ok = parse_optional_bool(visible)
            if not vis_ok or vis_bool is None:
                return {"ok": False, "error": "invalid_visible", "message": "Giá trị visible phải là true hoặc false."}

            if not member_has_channel_manage_permissions(guild, target_ch, actor):
                return {
                    "ok": False,
                    "error": "actor_missing_permission",
                    "required_permission": "Manage Permissions (Manage Roles)",
                    "message": (
                        f"Bạn ({actor.display_name}) không đủ quyền để chỉnh sửa quyền hiển thị kênh "
                        "(cần quyền **Manage Permissions / Manage Roles** hoặc **Administrator**)."
                    ),
                }
            bot_member = guild.me
            if bot_member is None:
                return {
                    "ok": False,
                    "error": "bot_member_unavailable",
                    "message": "Không xác định được quyền hiện tại của bot trong server.",
                }
            if not member_has_channel_manage_permissions(guild, target_ch, bot_member):
                return {
                    "ok": False,
                    "error": "bot_missing_permission",
                    "message": "Bot MQAI không có quyền Manage Permissions / Manage Roles để chỉnh sửa hiển thị kênh này.",
                }

            vis_target, target_err = await resolve_permission_target(guild, visibility_target or "")
            if target_err is not None or vis_target is None:
                return target_err or {"ok": False, "error": "target_not_found", "message": "Không tìm thấy đối tượng phân quyền."}

        audit_reason = format_audit_reason(actor, reason)
        if edit_kwargs:
            try:
                await target_ch.edit(**edit_kwargs, reason=audit_reason)
            except discord.Forbidden:
                return {"ok": False, "error": "forbidden", "message": "Bot không đủ quyền để chỉnh sửa kênh này."}
            except discord.HTTPException as exc:
                logger.error("Lỗi HTTP khi chỉnh sửa kênh '%s': %s", target_ch.name, exc)
                return {"ok": False, "error": "http_error", "message": f"Lỗi Discord khi chỉnh sửa kênh: {exc}"}

        if has_visible and vis_target is not None:
            try:
                await target_ch.set_permissions(vis_target, view_channel=vis_bool, reason=audit_reason)
            except discord.Forbidden:
                return {
                    "ok": False,
                    "error": "forbidden",
                    "partial_changes": changes or None,
                    "message": "Bot không đủ quyền để thay đổi quyền hiển thị kênh này.",
                }
            except discord.HTTPException as exc:
                logger.error("Lỗi HTTP khi chỉnh hiển thị kênh '%s': %s", target_ch.name, exc)
                return {
                    "ok": False,
                    "error": "http_error",
                    "partial_changes": changes or None,
                    "message": f"Lỗi Discord khi thay đổi quyền hiển thị kênh: {exc}",
                }
            target_label = (
                "@everyone"
                if isinstance(vis_target, discord.Role) and vis_target.is_default()
                else (f"@{vis_target.name}" if isinstance(vis_target, discord.Role) else vis_target.display_name)
            )
            changes["visibility"] = {
                "target": target_label,
                "target_id": str(vis_target.id),
                "view_channel": vis_bool,
            }

        logger.info("AI edit_channel: Đã chỉnh sửa kênh '%s' (%d) bởi %s | changes=%s", target_ch.name, target_ch.id, actor, changes)
        return {
            "ok": True,
            "action": "edit_channel",
            "channel_name": edit_kwargs.get("name", target_ch.name),
            "channel_id": str(target_ch.id),
            "changes": changes,
            "reason": reason or "Không nêu lý do",
        }

    async def _tool_delete_channel(
        self,
        guild: discord.Guild,
        actor: discord.Member,
        channel_query: str,
        reason: str = "",
    ) -> dict:
        perm_err = check_actor_and_bot_permission(guild, actor, "manage_channels", "Manage Channels")
        if perm_err is not None:
            return perm_err

        target_ch, ch_err = resolve_guild_channel(guild, channel_query)
        if ch_err is not None or target_ch is None:
            return ch_err or {"ok": False, "error": "channel_not_found", "message": "Không tìm thấy kênh."}

        ch_id = target_ch.id
        ch_name = target_ch.name
        ch_type = str(target_ch.type)
        audit_reason = format_audit_reason(actor, reason)
        try:
            await target_ch.delete(reason=audit_reason)
        except discord.Forbidden:
            return {"ok": False, "error": "forbidden", "message": "Bot không đủ quyền để xóa kênh này."}
        except discord.HTTPException as exc:
            logger.error("Lỗi HTTP khi xóa kênh '%s': %s", ch_name, exc)
            return {"ok": False, "error": "http_error", "message": f"Lỗi Discord khi xóa kênh: {exc}"}

        # Keep ai_channels.json clean if the deleted channel was an AI channel.
        removed_ai_entry = False
        try:
            removed_ai_entry = self.remove_ai_channel(guild.id, ch_id)
        except OSError:
            logger.warning("Không thể cập nhật %s sau khi xóa kênh %d.", self.ai_channels_file.name, ch_id)

        logger.info("AI delete_channel: Đã xóa %s '%s' (%d) bởi %s", ch_type, ch_name, ch_id, actor)
        return {
            "ok": True,
            "action": "delete_channel",
            "channel_name": ch_name,
            "channel_id": str(ch_id),
            "channel_type": ch_type,
            "removed_from_ai_channels": removed_ai_entry,
            "reason": reason or "Không nêu lý do",
        }

    async def _tool_purge_messages(
        self,
        guild: discord.Guild,
        actor: discord.Member,
        trigger_message: discord.Message,
        amount: object,
        channel_query: str = "",
        reason: str = "",
    ) -> dict:
        raw_ch = (channel_query or "").strip()
        if raw_ch:
            target_ch, ch_err = resolve_guild_channel(guild, raw_ch)
            if ch_err is not None or target_ch is None:
                if not member_has_guild_permission(guild, actor, "manage_messages"):
                    return {
                        "ok": False,
                        "error": "actor_missing_permission",
                        "tool": "purge_messages",
                        "required_permission": "Manage Messages",
                        "message": (
                            f"Bạn ({actor.display_name}) không đủ quyền để xóa tin nhắn "
                            "(cần quyền **Manage Messages** hoặc **Administrator**)."
                        ),
                    }
                return ch_err or {"ok": False, "error": "channel_not_found", "message": "Không tìm thấy kênh."}
        else:
            target_ch = trigger_message.channel

        if not member_has_channel_permission(guild, target_ch, actor, "manage_messages"):
            logger.info(
                "Từ chối purge_messages trong %s (channel=%s, actor=%s): thiếu quyền Manage Messages",
                guild.name,
                getattr(target_ch, "name", target_ch.id),
                actor,
            )
            return {
                "ok": False,
                "error": "actor_missing_permission",
                "tool": "purge_messages",
                "required_permission": "Manage Messages",
                "message": (
                    f"Bạn ({actor.display_name}) không đủ quyền để xóa tin nhắn trong kênh này "
                    "(cần quyền **Manage Messages** hoặc **Administrator**)."
                ),
            }

        if not isinstance(target_ch, (discord.TextChannel, discord.VoiceChannel, discord.StageChannel, discord.Thread)):
            return {
                "ok": False,
                "error": "unsupported_channel_type",
                "message": f"Kênh '{getattr(target_ch, 'name', target_ch.id)}' không hỗ trợ xóa tin nhắn hàng loạt.",
            }

        bot_member = guild.me
        if bot_member is None:
            return {
                "ok": False,
                "error": "bot_member_unavailable",
                "message": "Không xác định được quyền hiện tại của bot trong server.",
            }
        if not member_has_channel_permission(guild, target_ch, bot_member, "manage_messages"):
            return {
                "ok": False,
                "error": "bot_missing_permission",
                "message": "Bot MQAI không có quyền **Manage Messages** trong kênh này.",
            }
        if not member_has_channel_permission(guild, target_ch, bot_member, "read_message_history"):
            return {
                "ok": False,
                "error": "bot_missing_permission",
                "message": "Bot MQAI không có quyền **Read Message History** trong kênh này.",
            }

        if isinstance(amount, bool) or (isinstance(amount, float) and not amount.is_integer()):
            return {
                "ok": False,
                "error": "invalid_amount",
                "message": f"Số lượng tin nhắn phải là số nguyên từ 1 đến {MAX_PURGE_MESSAGES}.",
            }
        try:
            count = int(amount)
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_amount",
                "message": f"Số lượng tin nhắn phải là số nguyên từ 1 đến {MAX_PURGE_MESSAGES}.",
            }
        if count < 1 or count > MAX_PURGE_MESSAGES:
            return {
                "ok": False,
                "error": "invalid_amount",
                "message": f"Số lượng tin nhắn cần xóa phải từ 1 đến {MAX_PURGE_MESSAGES}.",
            }

        audit_reason = format_audit_reason(actor, reason)
        ch_name = getattr(target_ch, "name", str(target_ch.id))
        trigger_deleted = False
        try:
            if target_ch.id == trigger_message.channel.id:
                deleted = await target_ch.purge(limit=count, before=trigger_message, reason=audit_reason)
                try:
                    await trigger_message.delete()
                    trigger_deleted = True
                except discord.NotFound:
                    pass
                except (discord.Forbidden, discord.HTTPException) as exc:
                    logger.warning("Không thể xóa tin nhắn ra lệnh (%d): %s", trigger_message.id, exc)
            else:
                deleted = await target_ch.purge(limit=count, reason=audit_reason)
        except discord.Forbidden:
            return {
                "ok": False,
                "error": "forbidden",
                "message": "Bot không đủ quyền để xóa tin nhắn trong kênh này.",
            }
        except discord.HTTPException as exc:
            logger.error("Lỗi HTTP khi xóa %d tin nhắn trong '%s': %s", count, ch_name, exc)
            return {
                "ok": False,
                "error": "http_error",
                "message": f"Lỗi Discord khi xóa tin nhắn: {exc}",
            }

        deleted_count = len(deleted)
        total_deleted = deleted_count + (1 if trigger_deleted else 0)
        expected_total = count + (1 if target_ch.id == trigger_message.channel.id else 0)
        logger.info(
            "AI purge_messages: Đã xóa %d/%d tin nhắn (trước đó=%d, xóa tin nhắn ra lệnh=%s) trong '%s' (%d) bởi %s | Lý do: %s",
            total_deleted,
            expected_total,
            deleted_count,
            trigger_deleted,
            ch_name,
            target_ch.id,
            actor,
            reason,
        )
        return {
            "ok": True,
            "action": "purge_messages",
            "channel_name": ch_name,
            "channel_id": str(target_ch.id),
            "requested_amount": count,
            "deleted_count": deleted_count,
            "trigger_message_deleted": trigger_deleted,
            "total_deleted": total_deleted,
            "reason": reason or "Không nêu lý do",
        }

    async def execute_server_tool(
        self, name: str, args: dict, message: discord.Message
    ) -> dict:
        guild = message.guild
        if guild is None or not isinstance(message.author, discord.Member):
            return {"ok": False, "error": "guild_only", "message": "Chức năng này chỉ dùng được trong server."}

        logger.info("AI gọi tool '%s' (guild=%s, user=%s, args=%s)", name, guild.name, message.author, args)

        if name == "purge_messages":
            return await self._tool_purge_messages(
                guild,
                message.author,
                message,
                args.get("amount"),
                str(args.get("channel", "")),
                str(args.get("reason", "")),
            )

        caller_perm_err = check_caller_tool_permission(guild, message.author, name)
        if caller_perm_err is not None:
            logger.info(
                "Từ chối tool '%s' trong %s (actor=%s): thiếu quyền %s",
                name,
                guild.name,
                message.author,
                caller_perm_err.get("required_permission"),
            )
            return caller_perm_err

        if name == "get_server_info":
            return self._tool_get_server_info(guild)
        if name == "list_channels":
            return self._tool_list_channels(guild)
        if name == "list_roles":
            return self._tool_list_roles(guild)
        if name == "list_members":
            return self._tool_list_members(guild, str(args.get("query", "")))
        if name == "kick_member":
            return await self._tool_kick_member(
                guild, message.author, str(args.get("target", "")), str(args.get("reason", ""))
            )
        if name == "ban_member":
            return await self._tool_ban_member(
                guild,
                message.author,
                str(args.get("target", "")),
                str(args.get("reason", "")),
                args.get("delete_message_days", 0),
            )
        if name == "timeout_member":
            return await self._tool_timeout_member(
                guild,
                message.author,
                str(args.get("target", "")),
                args.get("duration_minutes", 0),
                str(args.get("reason", "")),
            )
        if name == "assign_role":
            return await self._tool_assign_role(
                guild,
                message.author,
                str(args.get("target", "")),
                str(args.get("role", "")),
                str(args.get("reason", "")),
            )
        if name == "remove_role":
            return await self._tool_remove_role(
                guild,
                message.author,
                str(args.get("target", "")),
                str(args.get("role", "")),
                str(args.get("reason", "")),
            )
        if name == "get_role_permissions":
            return self._tool_get_role_permissions(guild, str(args.get("role", "")))
        if name == "edit_role_permissions":
            return await self._tool_edit_role_permissions(
                guild,
                message.author,
                str(args.get("role", "")),
                args.get("grant"),
                args.get("revoke"),
                str(args.get("reason", "")),
            )
        if name == "move_role_position":
            return await self._tool_move_role_position(
                guild,
                message.author,
                str(args.get("role", "")),
                args.get("position", 0),
                str(args.get("reason", "")),
            )
        if name == "create_channel":
            return await self._tool_create_channel(
                guild,
                message.author,
                str(args.get("name", "")),
                str(args.get("channel_type", "text")),
                str(args.get("category", "")),
                str(args.get("reason", "")),
            )
        if name == "edit_channel":
            return await self._tool_edit_channel(
                guild,
                message.author,
                str(args.get("channel", "")),
                args.get("name"),
                args.get("slowmode_delay"),
                args.get("nsfw"),
                args.get("visible"),
                args.get("visibility_target"),
                str(args.get("reason", "")),
            )
        if name == "delete_channel":
            return await self._tool_delete_channel(
                guild,
                message.author,
                str(args.get("channel", "")),
                str(args.get("reason", "")),
            )
        return {"ok": False, "error": "unknown_tool", "message": f"Tool '{name}' không tồn tại."}

    async def ask_gemini(self, prompt: str, message: discord.Message | None = None) -> str | None:
        use_tools = message is not None and message.guild is not None
        active_config = self.guild_generate_config if use_tools else self.generate_config
        if use_tools and isinstance(message.author, discord.Member):
            caller_ctx = build_caller_permission_context(message.guild, message.author)
            prompt_text = f"{caller_ctx}\n{prompt}"
        else:
            prompt_text = prompt

        contents: list[types.Content] = []
        ctx_key: tuple[int, int] | None = None
        if message is not None:
            ctx_key = (message.channel.id, message.author.id)
            contents.extend(self._get_context_contents(*ctx_key))
        contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])
        )

        try:
            for _ in range(MAX_TOOL_ROUNDS + 1):
                response = await asyncio.wait_for(
                    self.genai_client.aio.models.generate_content(
                        model=self.config.gemini_model,
                        contents=contents,
                        config=active_config,
                    ),
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )

                function_calls = response.function_calls if use_tools else None
                if not function_calls:
                    text = (response.text or "").strip()
                    if not text:
                        logger.warning("Gemini trả về nội dung rỗng (có thể do bộ lọc an toàn hoặc hết token).")
                        return "Xin lỗi, mình chưa thể tạo câu trả lời cho nội dung này."
                    if ctx_key is not None:
                        self._append_context_turn(ctx_key[0], ctx_key[1], prompt, text)
                    return text

                if response.candidates and response.candidates[0].content is not None:
                    contents.append(response.candidates[0].content)

                response_parts: list[types.Part] = []
                denied_messages: list[str] = []
                silent_purge_succeeded = False
                for fc in function_calls:
                    fc_args = dict(fc.args) if fc.args else {}
                    tool_result = await self.execute_server_tool(fc.name, fc_args, message)
                    if (
                        len(function_calls) == 1
                        and fc.name == "purge_messages"
                        and tool_result.get("ok")
                    ):
                        silent_purge_succeeded = True
                    if not tool_result.get("ok") and tool_result.get("error") in ACTOR_DENIAL_ERRORS:
                        denied_messages.append(
                            str(tool_result.get("message", "Bạn không đủ quyền để thực hiện hành động này."))
                        )
                    response_parts.append(
                        types.Part.from_function_response(
                            name=fc.name,
                            response=tool_result,
                            id=fc.id,
                        )
                    )
                if silent_purge_succeeded:
                    return None
                if denied_messages and len(denied_messages) == len(function_calls):
                    unique_msgs = list(dict.fromkeys(denied_messages))
                    denial_reply = "Từ chối thực hiện: " + " ".join(unique_msgs)
                    if ctx_key is not None:
                        self._append_context_turn(ctx_key[0], ctx_key[1], prompt, denial_reply)
                    return denial_reply
                contents.append(types.Content(role="user", parts=response_parts))

            logger.warning("Gemini vượt quá số vòng gọi tool tối đa (%d).", MAX_TOOL_ROUNDS)
            return "Xin lỗi, yêu cầu cần quá nhiều bước xử lý. Bạn hãy hỏi cụ thể hơn nhé."

        except asyncio.TimeoutError:
            logger.error("Hết thời gian chờ khi gọi Gemini API (%ss).", REQUEST_TIMEOUT_SECONDS)
            return "Xin lỗi, Gemini phản hồi quá lâu. Bạn thử lại sau nhé."

        except genai_errors.APIError as err:
            code = getattr(err, "code", None)
            status = str(getattr(err, "status", "") or "").upper()
            err_msg = str(err)
            logger.error("Lỗi Gemini API (code=%s, status=%s): %s", code, status, err_msg)

            if code == 429 or "RESOURCE_EXHAUSTED" in status:
                return "Hiện đã vượt giới hạn lượt gọi API (quota/rate limit). Bạn thử lại sau ít phút nhé."
            if (
                code in (401, 403)
                or "API_KEY_INVALID" in err_msg.upper()
                or "API KEY" in err_msg.upper()
            ):
                return "Cấu hình GEMINI_API_KEY không hợp lệ hoặc không có quyền truy cập. Vui lòng kiểm tra lại."
            if code == 404:
                return f"Không tìm thấy model `{self.config.gemini_model}`. Vui lòng kiểm tra lại GEMINI_MODEL."
            if isinstance(code, int) and code >= 500:
                return "Dịch vụ Gemini đang gặp sự cố tạm thời. Bạn thử lại sau nhé."
            return "Đã xảy ra lỗi khi gọi Gemini API. Vui lòng thử lại sau."

        except OSError as err:
            logger.error("Lỗi kết nối mạng khi gọi Gemini API: %s", err)
            return "Không thể kết nối tới Gemini API do lỗi mạng. Bạn thử lại sau nhé."

        except Exception:
            logger.exception("Lỗi không xác định khi gọi Gemini API.")
            return "Xin lỗi, MQAI đang gặp sự cố nội bộ. Vui lòng thử lại sau."

    async def safe_reply(self, message: discord.Message, content: str) -> None:
        safe_content = truncate_for_discord(content)
        try:
            await message.reply(safe_content, mention_author=False)
        except discord.Forbidden:
            logger.error("Bot không có quyền gửi/trả lời tin nhắn trong kênh %s.", message.channel)
        except discord.HTTPException as err:
            try:
                await message.channel.send(safe_content)
            except discord.Forbidden:
                logger.error("Bot không có quyền gửi tin nhắn trong kênh %s.", message.channel)
            except discord.HTTPException as send_err:
                logger.error("Lỗi Discord khi gửi phản hồi (reply=%s, send=%s)", err, send_err)

    async def on_message(self, message: discord.Message) -> None:
        # Ignore messages from bots (including this bot itself)
        if message.author.bot:
            return
        if self.user is None or message.author.id == self.user.id:
            return
        if not message.content:
            return

        # Handle !! prefix commands first so they never trigger Gemini replies
        # inside AI channels.
        if message.content.startswith(COMMAND_PREFIX):
            await self.process_commands(message)
            return

        guild_id = message.guild.id if message.guild else None
        if self.is_ai_channel(guild_id, message.channel.id):
            # In AI channels, respond directly without needing the "mqai" prefix.
            prompt = re.sub(rf"<@!?{self.user.id}>", "", message.content)
            prompt = re.sub(r"[ \t]{2,}", " ", prompt)
            prompt = re.sub(r"\n[ \t]+", "\n", prompt).strip()
            if not prompt:
                return
        else:
            prompt = extract_prompt(message.content, self.user.id)
            if prompt is None:
                return
            if not prompt:
                await self.safe_reply(message, EMPTY_PROMPT_REPLY)
                return

        if len(prompt) > self.config.max_input_chars:
            logger.info(
                "Cắt ngắn input từ %d xuống %d ký tự (user=%s).",
                len(prompt),
                self.config.max_input_chars,
                message.author,
            )
            prompt = prompt[: self.config.max_input_chars].strip()

        async with message.channel.typing():
            reply_text = await self.ask_gemini(prompt, message=message)

        if reply_text is None:
            return
        await self.safe_reply(message, reply_text)


def register_commands(bot: MQAIBot) -> None:
    @bot.command(name="add")
    @commands.guild_only()
    @commands.has_permissions(manage_channels=True)
    async def add_channel_command(ctx: commands.Context, raw_channel: str) -> None:
        channel_id = parse_channel_id(raw_channel)
        if channel_id is None:
            await bot.safe_reply(
                ctx.message,
                f"Channel ID không hợp lệ. Ví dụ: `{COMMAND_PREFIX}add 123456789012345678` "
                f"hoặc `{COMMAND_PREFIX}add #channel`.",
            )
            return

        guild = ctx.guild
        if guild is None:
            await bot.safe_reply(ctx.message, "Lệnh này chỉ có thể sử dụng trong server.")
            return

        target_channel = guild.get_channel_or_thread(channel_id)
        if target_channel is None:
            try:
                fetched = await guild.fetch_channel(channel_id)
                target_channel = fetched
            except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                await bot.safe_reply(
                    ctx.message,
                    f"Không tìm thấy channel `{channel_id}` trong server này (hoặc bot không có quyền xem).",
                )
                return

        if not isinstance(target_channel, discord.abc.Messageable):
            await bot.safe_reply(
                ctx.message,
                f"Kênh <#{target_channel.id}> không hỗ trợ gửi/nhận tin nhắn văn bản.",
            )
            return

        try:
            added = bot.add_ai_channel(guild.id, target_channel.id)
        except OSError as err:
            logger.error("Không thể lưu file %s: %s", AI_CHANNELS_FILE.name, err)
            await bot.safe_reply(ctx.message, "Không thể lưu cấu hình channel AI. Vui lòng kiểm tra quyền ghi file.")
            return

        if not added:
            await bot.safe_reply(
                ctx.message,
                f"Kênh <#{target_channel.id}> đã có trong danh sách channel AI rồi.",
            )
            return

        logger.info(
            "Đã thêm AI channel %s (%d) cho server %s (%d) bởi %s.",
            getattr(target_channel, "name", target_channel.id),
            target_channel.id,
            guild.name,
            guild.id,
            ctx.author,
        )
        await bot.safe_reply(
            ctx.message,
            f"Đã thêm <#{target_channel.id}> vào danh sách channel AI! ",
        )

    @bot.command(name="remove")
    @commands.guild_only()
    @commands.has_permissions(manage_channels=True)
    async def remove_channel_command(ctx: commands.Context, raw_channel: str) -> None:
        channel_id = parse_channel_id(raw_channel)
        if channel_id is None:
            await bot.safe_reply(
                ctx.message,
                f"Channel ID không hợp lệ. Ví dụ: `{COMMAND_PREFIX}remove 123456789012345678` "
                f"hoặc `{COMMAND_PREFIX}remove #channel`.",
            )
            return

        guild = ctx.guild
        if guild is None:
            await bot.safe_reply(ctx.message, "Lệnh này chỉ có thể sử dụng trong server.")
            return

        try:
            removed = bot.remove_ai_channel(guild.id, channel_id)
        except OSError as err:
            logger.error("Không thể lưu file %s: %s", AI_CHANNELS_FILE.name, err)
            await bot.safe_reply(ctx.message, "Không thể lưu cấu hình channel AI. Vui lòng kiểm tra quyền ghi file.")
            return

        if not removed:
            await bot.safe_reply(
                ctx.message,
                f"Kênh <#{channel_id}> không có trong danh sách channel AI.",
            )
            return

        logger.info(
            "Đã xóa AI channel %d khỏi server %s (%d) bởi %s.",
            channel_id,
            guild.name,
            guild.id,
            ctx.author,
        )
        await bot.safe_reply(
            ctx.message,
            f"Đã xóa <#{channel_id}> khỏi danh sách channel AI.",
        )

    @bot.command(name="reset", aliases=["clearctx"])
    async def reset_context_command(ctx: commands.Context) -> None:
        cleared = bot.clear_context(ctx.channel.id, ctx.author.id)
        if cleared:
            await bot.safe_reply(ctx.message, "Đã xóa ngữ cảnh trò chuyện gần đây của bạn trong kênh này.")
        else:
            await bot.safe_reply(ctx.message, "Hiện chưa có ngữ cảnh nào được lưu cho bạn trong kênh này.")

    @bot.command(name="help")
    async def help_command(ctx: commands.Context) -> None:
        ttl_seconds = bot.config.context_ttl_seconds
        if ttl_seconds % 60 == 0:
            ttl_text = f"{ttl_seconds // 60} phút"
        else:
            ttl_text = f"{ttl_seconds} giây"

        help_text = (
            "**Hướng dẫn sử dụng MQAI**\n"
            "\n"
            "**1. Trò chuyện với AI**\n"
            "- Ở kênh thường: mention `@MQAI <câu hỏi>` hoặc bắt đầu bằng `MQAI <câu hỏi>` "
            "(không phân biệt hoa/thường, hỗ trợ dấu `,` hoặc `:`).\n"
            "- Ở **channel AI**: nhắn trực tiếp không cần prefix `MQAI` "
            f"(lệnh bắt đầu bằng `{COMMAND_PREFIX}` sẽ không gọi AI).\n"
            f"- Bot lưu tối đa **{bot.config.max_context_turns} lượt** ngữ cảnh gần nhất "
            f"của bạn trong mỗi kênh (tự hết hạn sau **{ttl_text}**).\n"
            "\n"
            f"**2. Lệnh prefix (`{COMMAND_PREFIX}`)**\n"
            f"- `{COMMAND_PREFIX}help` — Xem hướng dẫn sử dụng này.\n"
            f"- `{COMMAND_PREFIX}reset` *(hoặc `{COMMAND_PREFIX}clearctx`)* — "
            "Xóa ngữ cảnh trò chuyện gần đây của bạn trong kênh hiện tại.\n"
            f"- `{COMMAND_PREFIX}add <#channel | channel_id>` — "
            "Thêm channel AI *(cần quyền **Manage Channels**)*.\n"
            f"- `{COMMAND_PREFIX}remove <#channel | channel_id>` — "
            "Xóa channel AI *(cần quyền **Manage Channels**)*.\n"
            "\n"
            "**3. Tra cứu & quản lý server bằng ngôn ngữ tự nhiên**\n"
            "- **Tra cứu:** xem thông tin server, liệt kê kênh/role, tìm thành viên, xem permission của role.\n"
            "- **Moderation:** kick, ban (kèm tùy chọn xóa tin nhắn 0–7 ngày), "
            "timeout (1 phút – 28 ngày, hoặc gỡ timeout), xóa tin nhắn gần nhất (1–100 tin).\n"
            "- **Role & Channel:** thêm/gỡ role, sửa permission/thứ hạng role, tạo/sửa/xóa channel "
            "(text, voice, category; slowmode, NSFW, ẩn/hiện kênh).\n"
            "- Mọi thao tác quản lý đều kiểm tra quyền của bạn, quyền bot và thứ bậc role trước khi thực thi."
        )
        await bot.safe_reply(ctx.message, help_text)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    config = load_config()
    bot = MQAIBot(config)
    register_commands(bot)
    try:
        bot.run(config.discord_token, log_handler=None)
    except discord.LoginFailure:
        logger.error("DISCORD_TOKEN không hợp lệ. Vui lòng kiểm tra lại file .env.")
        sys.exit(1)
    except discord.PrivilegedIntentsRequired:
        logger.error(
            "Thiếu Privileged Gateway Intents! Hãy vào Discord Developer Portal -> "
            "Bot -> Privileged Gateway Intents -> bật cả 'Message Content Intent' và 'Server Members Intent'."
        )
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Đã dừng MQAI.")


if __name__ == "__main__":
    main()
