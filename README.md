# MQAI Discord Chatbot

Chatbot Discord sử dụng Python, `discord.py` và SDK mới `google-genai`, được tối ưu để phản hồi ngắn gọn, tiết kiệm token và chạy trực tiếp trên máy tính cá nhân (local PC).

## Tính năng chính

- **Trigger thông minh:**
  - Ở kênh thường: chỉ phản hồi khi tin nhắn mention trực tiếp `@MQAI` hoặc bắt đầu bằng `MQAI` (không phân biệt hoa/thường, hỗ trợ dấu cách, dấu phẩy, dấu hai chấm như `mqai ...`, `MQAI: ...`, `MQAI, ...`).
  - Ở **channel AI**: trả lời trực tiếp mọi tin nhắn của người dùng mà không cần prefix `mqai` (lệnh bắt đầu bằng `!!` sẽ không kích hoạt Gemini).
  - Bỏ qua tin nhắn từ bot khác và chính bot.
- **Lệnh prefix (`!!`):**
  - `!!add <channel_id>` hoặc `!!add <#channel_id>` để thêm channel AI (yêu cầu quyền **Manage Channels**).
  - `!!remove <channel_id>` hoặc `!!remove <#channel_id>` để xóa channel AI (yêu cầu quyền **Manage Channels**).
  - `!!reset` *(alias: `!!clearctx`)* để xóa ngữ cảnh trò chuyện gần đây của bạn trong kênh hiện tại.
  - Dữ liệu server và channel được lưu tự động trong file `ai_channels.json`.
- **Tối ưu token:**
  - Mặc định dùng model `gemini-3.5-flash-lite` (có thể đổi trong `.env`).
  - Giới hạn `max_output_tokens` (mặc định `250`) và `MAX_INPUT_CHARS` (mặc định `500`).
  - Dùng `thinking_level=MINIMAL` cho `gemini-3.5-flash-lite` (và `thinking_budget=0` nếu chuyển về `gemini-2.5-flash`) để tiết kiệm token và phản hồi nhanh.
  - Lưu ngữ cảnh hội thoại ngắn hạn theo từng người dùng trong mỗi kênh (mặc định tối đa `3` lượt, tự hết hạn sau `600` giây, mỗi lượt nén tối đa `300` ký tự); có thể xóa thủ công bằng `!!reset` hoặc `!!clearctx`.
  - `system_instruction` yêu cầu trả lời ngắn gọn bằng tiếng Việt (khoảng 3–4 câu).
- **Truy cập dữ liệu & quản lý server bằng AI (Function Calling):**
  - Đọc dữ liệu thật của server: số lượng thành viên (tổng, người dùng thật, bot), danh sách kênh, vai trò (roles), tìm kiếm thành viên, đọc permission của role.
  - Quản lý thành viên qua ngôn ngữ tự nhiên: **kick**, **ban** (kèm tùy chọn xóa tin nhắn 0–7 ngày), **timeout** (1 phút – 28 ngày, hoặc `0` để gỡ timeout), **xóa N tin nhắn gần nhất** (1–100 tin; khi ở cùng kênh sẽ xóa kèm tin nhắn ra lệnh và hoạt động **im lặng / silent purge** — không gửi phản hồi xác nhận sau khi xóa thành công, chỉ báo lỗi nếu thiếu quyền hoặc thất bại).
  - Quản lý role & channel qua ngôn ngữ tự nhiên: **thêm/gỡ role cho người dùng**, **đọc và chỉnh sửa permission của role**, **thay đổi thứ hạng (position) của role**, **tạo, chỉnh sửa (tên, slowmode, NSFW, hiển thị/ẩn kênh theo role/thành viên) và xóa channel** (`text`, `voice`, `category`; tự dọn `ai_channels.json` nếu xóa channel AI).
  - Kiểm tra chặt chẽ quyền của người gọi ngay trước khi thực thi mọi lệnh moderator (cả qua ngữ cảnh gửi AI lẫn kiểm tra cứng trong `execute_server_tool`, từ chối ngay kèm lý do nếu thiếu quyền hoặc role quá thấp), kiểm tra quyền bot, thứ bậc role (role hierarchy), chống leo thang quyền khi sửa permission role, chống tự kick/ban/timeout bản thân, bot và chủ server, đồng thời ghi lý do vào Audit Log.
- **Trải nghiệm & xử lý lỗi:** Hiển thị `typing()`, reply trực tiếp vào tin nhắn người dùng, tự cắt ngắn nếu vượt quá 2000 ký tự, bắt lỗi API/mạng/quota/key sai/timeout an toàn và log ra terminal.

## Cấu trúc dự án

```text
.
├── bot.py              # Mã nguồn chính của bot MQAI
├── ai_channels.json    # Tự động tạo khi dùng !!add để lưu server & channel AI
├── requirements.txt    # Danh sách thư viện Python
├── .env.example        # Mẫu cấu hình biến môi trường
├── .gitignore          # Bỏ qua .env, __pycache__, venv
└── README.md           # Hướng dẫn cài đặt và sử dụng
```

## Chuẩn bị trước khi chạy

1. **Tạo Discord Bot & lấy `DISCORD_TOKEN`:**
   - Truy cập [Discord Developer Portal](https://discord.com/developers/applications) → **New Application** → đặt tên (ví dụ: `MQAI`).
   - Vào mục **Bot** → **Reset Token** (hoặc **Copy**) để lấy `DISCORD_TOKEN`.
   - Trong mục **Bot** → **Privileged Gateway Intents** → **bật cả `Message Content Intent` và `Server Members Intent`** → **Save Changes**.
   - Vào mục **OAuth2** → **URL Generator** → chọn scope `bot` → cấp quyền `Send Messages`, `Read Message History`, `View Channels`, `Kick Members`, `Ban Members`, `Moderate Members`, `Manage Roles`, `Manage Channels`, `Manage Messages` → mở link để mời bot vào server. *(Nhớ kéo role của bot lên cao hơn role của các thành viên/role cần quản lý.)*
2. **Lấy `GEMINI_API_KEY`:**
   - Truy cập [Google AI Studio](https://aistudio.google.com/apikey) để tạo API key.

## Hướng dẫn cài đặt và chạy trên Local PC

Yêu cầu: **Python 3.10+**.

### Windows (PowerShell)

```powershell
# 1. Tạo môi trường ảo
python -m venv venv

# 2. Kích hoạt môi trường ảo
.\venv\Scripts\Activate.ps1

# 3. Cài đặt thư viện
pip install -r requirements.txt

# 4. Tạo file .env từ .env.example
Copy-Item .env.example .env

# 5. Mở file .env và điền DISCORD_TOKEN, GEMINI_API_KEY, sau đó chạy bot
python bot.py
```

*(Nếu dùng Command Prompt `cmd`, thay bước 2 bằng `venv\Scripts\activate.bat` và bước 4 bằng `copy .env.example .env`.)*

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python bot.py
```

## Cấu hình `.env`

| Biến | Mặc định | Mô tả |
| --- | --- | --- |
| `DISCORD_TOKEN` | *(bắt buộc)* | Token của Discord bot |
| `GEMINI_API_KEY` | *(bắt buộc)* | API key từ Google AI Studio |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Tên model Gemini sử dụng |
| `MAX_OUTPUT_TOKENS` | `250` | Số token đầu ra tối đa mỗi câu trả lời |
| `MAX_INPUT_CHARS` | `500` | Số ký tự đầu vào tối đa gửi lên Gemini |
| `MAX_CONTEXT_TURNS` | `3` | Số lượt hội thoại gần nhất được lưu cho mỗi người dùng trong mỗi kênh |
| `CONTEXT_TTL_SECONDS` | `600` | Thời gian hết hạn của ngữ cảnh hội thoại (giây) |
| `CONTEXT_ENTRY_MAX_CHARS` | `300` | Số ký tự tối đa cho mỗi lượt được nén và lưu trong ngữ cảnh |

## Cách dùng thử trên Discord

### 1. Chat thông thường (cần mention hoặc prefix `mqai`)
- `MQAI hôm nay nên ăn gì?`
- `mqai: Python là gì?`
- `MQAI, cho mình 1 mẹo học nhanh.`
- `@MQAI tóm tắt về điện toán đám mây.`
- `MQAI` *(bot sẽ nhắc bạn nhập câu hỏi)*
- `mqaibot hello` hoặc `chào mqai` *(bot sẽ bỏ qua)*

### 2. Chế độ Channel AI & quản lý ngữ cảnh (lệnh prefix `!!`)
Yêu cầu quyền **Manage Channels**:
- `!!add 123456789012345678`
- `!!add #ten-channel` *(hoặc `!!add <#123456789012345678>`)*
- `!!remove 123456789012345678`
- `!!remove #ten-channel` *(hoặc `!!remove <#123456789012345678>`)*

Lệnh quản lý ngữ cảnh (mọi thành viên đều dùng được):
- `!!reset` *(hoặc `!!clearctx`)* — xóa ngữ cảnh trò chuyện gần đây của bạn trong kênh hiện tại.

Sau khi thêm, bạn có thể nhắn trực tiếp trong channel đó mà không cần gõ `mqai`. Dữ liệu được lưu vào `ai_channels.json` theo dạng:

```json
{
  "guild_id": [
    123456789012345678
  ]
}
```

### 3. Truy cập dữ liệu & quản lý server qua AI
- `MQAI server này có bao nhiêu thành viên?`
- `MQAI liệt kê các kênh và role của server`
- `MQAI tìm thành viên tên Minh`
- `MQAI kick @User vì spam` *(cần quyền **Kick Members**)*
- `MQAI ban @User xóa tin nhắn 1 ngày vì quảng cáo` *(cần quyền **Ban Members**)*
- `MQAI timeout @User 10 phút vì nói tục` *(cần quyền **Moderate Members**)*
- `MQAI gỡ timeout cho @User`
- `MQAI thêm role @Member cho @User` *(cần quyền **Manage Roles**)*
- `MQAI gỡ role @Member khỏi @User` *(cần quyền **Manage Roles**)*
- `MQAI xem permission của role Mod`
- `MQAI cấp quyền manage_messages và tắt mention_everyone cho role Mod` *(cần quyền **Manage Roles**)*
- `MQAI chuyển role VIP lên vị trí 3` *(cần quyền **Manage Roles**)*
- `MQAI tạo kênh text tên thong-bao trong category Chung` *(cần quyền **Manage Channels**)*
- `MQAI đổi tên kênh #kenh-cu thành kenh-moi và bật slowmode 10 giây` *(cần quyền **Manage Channels**)*
- `MQAI ẩn kênh #noi-bo với @everyone` *(cần quyền **Manage Channels** và **Manage Permissions / Manage Roles**)*
- `MQAI bật NSFW cho kênh #anh-18` *(cần quyền **Manage Channels**)*
- `MQAI xóa kênh #kenh-cu` *(cần quyền **Manage Channels**)*
- `MQAI xóa 10 tin nhắn gần nhất` *(cần quyền **Manage Messages**)*
- `MQAI xóa 5 tin nhắn gần nhất trong #spam` *(cần quyền **Manage Messages**)*

## Xử lý sự cố thường gặp

- **`PrivilegedIntentsRequired`**: Chưa bật **Message Content Intent** và **Server Members Intent** trong Discord Developer Portal.
- **`DISCORD_TOKEN không hợp lệ`**: Kiểm tra lại token trong file `.env` (không dư dấu ngoặc kép hoặc khoảng trắng).
- **Lỗi `429` / Quota**: Bạn đã chạm giới hạn lượt gọi miễn phí của Gemini API, hãy đợi ít phút rồi thử lại.
- **Không thấy bot trả lời**: Kiểm tra bot đã có quyền `View Channels`, `Send Messages` và `Read Message History` ở kênh đó chưa.
