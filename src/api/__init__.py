"""
FastAPI REST & NDJSON Streaming routes.

Cửa vào của backend: nhận HTTP, đổi sang lời gọi Python rồi trả JSON. Không chứa logic y khoa.
  routes_chat.py     luồng chat chính (gửi tin nhắn, tải file, xem lại file)
  routes_session.py  tạo / xem / xóa phiên, lưu hồ sơ nhập từ form, bấm "hữu ích"
  routes_system.py   trạng thái hệ thống, tra cứu tri thức, form đánh giá, bảng Q
  deps.py            thứ dùng chung: get_orchestrator() và hàm đổi bản ghi DB sang dict
"""
