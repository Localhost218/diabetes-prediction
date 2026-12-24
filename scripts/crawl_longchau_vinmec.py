"""
Crawl dữ liệu thuốc và phác đồ điều trị đái tháo đường từ Nhà thuốc FPT Long Châu & Hệ thống Y tế Vinmec:
  1. Lưu dữ liệu thô (raw HTML + metadata không chỉnh sửa) vào:
     - `data/download/long_chau/`
     - `data/download/vinmec/`
  2. Chuẩn hóa thành tài liệu Markdown & cập nhật bộ ba đồ thị tri thức vào `data/output/kb/kb_sources/`

Chạy:
    .venv/bin/python scripts/crawl_longchau_vinmec.py     # chỉ tải trang chưa có; xóa file .html để tải lại
"""

import html
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from curl_cffi import requests as cffi_requests

BASE_DIR = Path(__file__).resolve().parent.parent
LONGCHAU_RAW_DIR = BASE_DIR / "data" / "download" / "long_chau"
VINMEC_RAW_DIR = BASE_DIR / "data" / "download" / "vinmec"
DOWNLOAD_DIR = BASE_DIR / "data" / "download"
KB_OUT_DIR = BASE_DIR / "data" / "output" / "kb" / "kb_sources"

SOURCES = [
    {
        "slug": "longchau_danh_muc_thuoc_tri_tieu_duong",
        "provider": "Nhà thuốc FPT Long Châu",
        "target_dir": "long_chau",
        "url": "https://nhathuoclongchau.com.vn/thuoc/thuoc-tri-tieu-duong",
        "drug_group": "Danh mục thuốc trị tiểu đường",
    },
    {
        "slug": "longchau_cac_nhom_thuoc_tieu_duong",
        "provider": "Nhà thuốc FPT Long Châu",
        "target_dir": "long_chau",
        "url": "https://nhathuoclongchau.com.vn/bai-viet/cac-nhom-thuoc-tieu-duong-va-uu-nhuoc-diem-cua-thuoc-dieu-tri-tieu-duong.html",
        "drug_group": "Tổng quan các nhóm thuốc tiểu đường",
    },
    {
        "slug": "longchau_glucophage_500mg_metformin",
        "provider": "Nhà thuốc FPT Long Châu",
        "target_dir": "long_chau",
        "url": "https://nhathuoclongchau.com.vn/thuoc/glucophage-500mg-3584.html",
        "drug_group": "Biguanide (Metformin 500mg)",
    },
    {
        "slug": "longchau_glucophage_850mg_metformin",
        "provider": "Nhà thuốc FPT Long Châu",
        "target_dir": "long_chau",
        "url": "https://nhathuoclongchau.com.vn/thuoc/glucophage-850mg-3583.html",
        "drug_group": "Biguanide (Metformin 850mg)",
    },
    {
        "slug": "longchau_forxiga_10mg_dapagliflozin",
        "provider": "Nhà thuốc FPT Long Châu",
        "target_dir": "long_chau",
        "url": "https://nhathuoclongchau.com.vn/thuoc/forxiga-10mg-3713.html",
        "drug_group": "Ức chế SGLT2 (Dapagliflozin 10mg)",
    },
    {
        "slug": "longchau_jardiance_25mg_empagliflozin",
        "provider": "Nhà thuốc FPT Long Châu",
        "target_dir": "long_chau",
        "url": "https://nhathuoclongchau.com.vn/thuoc/jardiance-25mg-30v-18702.html",
        "drug_group": "Ức chế SGLT2 (Empagliflozin 25mg)",
    },
    {
        "slug": "longchau_januvia_100mg_sitagliptin",
        "provider": "Nhà thuốc FPT Long Châu",
        "target_dir": "long_chau",
        "url": "https://nhathuoclongchau.com.vn/thuoc/januvia-100mg-3386.html",
        "drug_group": "Ức chế DPP-4 (Sitagliptin 100mg)",
    },
    {
        "slug": "longchau_trajenta_5mg_linagliptin",
        "provider": "Nhà thuốc FPT Long Châu",
        "target_dir": "long_chau",
        "url": "https://nhathuoclongchau.com.vn/thuoc/trajenta-5mg-1945.html",
        "drug_group": "Ức chế DPP-4 (Linagliptin 5mg)",
    },
    {
        "slug": "longchau_diamicron_mr_60mg_gliclazide",
        "provider": "Nhà thuốc FPT Long Châu",
        "target_dir": "long_chau",
        "url": "https://nhathuoclongchau.com.vn/thuoc/diamicron-mr-60mg-4015.html",
        "drug_group": "Sulfonylurea thế hệ 2 (Gliclazide MR 60mg)",
    },
    {
        "slug": "longchau_lantus_solostar_insulin_glargine",
        "provider": "Nhà thuốc FPT Long Châu",
        "target_dir": "long_chau",
        "url": "https://nhathuoclongchau.com.vn/thuoc/lantus-solostar-3ml-3289.html",
        "drug_group": "Insulin nền tác dụng kéo dài (Insulin Glargine)",
    },
    {
        "slug": "vinmec_phac_do_dieu_tri_tieu_duong_type_2",
        "provider": "Hệ thống Y tế Vinmec",
        "target_dir": "vinmec",
        "url": "https://www.vinmec.com/vie/bai-viet/phac-do-dieu-tri-tieu-duong-type-2-vi",
        "drug_group": "Phác đồ điều trị tiểu đường type 2",
    },
    {
        "slug": "vinmec_thuoc_dieu_tri_dai_thao_duong_type_2",
        "provider": "Hệ thống Y tế Vinmec",
        "target_dir": "vinmec",
        "url": "https://www.vinmec.com/vie/bai-viet/thuoc-dieu-tri-dai-thao-duong-type-2-vi",
        "drug_group": "Thuốc điều trị đái tháo đường type 2",
    },
    {
        "slug": "vinmec_cac_nhom_thuoc_dieu_tri_dai_thao_duong",
        "provider": "Hệ thống Y tế Vinmec",
        "target_dir": "vinmec",
        "url": "https://www.vinmec.com/vie/bai-viet/cac-nhom-thuoc-dieu-tri-dai-thao-duong-vi",
        "drug_group": "Các nhóm thuốc điều trị đái tháo đường",
    },
    {
        "slug": "vinmec_cac_loai_insulin_va_cach_dung",
        "provider": "Hệ thống Y tế Vinmec",
        "target_dir": "vinmec",
        "url": "https://www.vinmec.com/vie/bai-viet/cac-loai-insulin-dieu-tri-dai-thao-duong-va-cach-dung-vi",
        "drug_group": "Các loại Insulin điều trị đái tháo đường và cách dùng",
    },
    # ---- Văn bản Bộ Y tế (bản đăng lại nguyên văn trên vnras.com) ----
    {"slug": "vnras_qd_3087_byt_tien_dai_thao_duong", "provider": "Bộ Y tế — QĐ 3087/QĐ-BYT (bản đăng lại trên vnras.com)",
     "target_dir": "bo_y_te_vn", "start": "<article", "end": ["</article>"],
     "url": "https://vnras.com/huong-dan-chan-doan-va-dieu-tri-tien-dai-thao-duong-theo-bo-y-te-quyet-dinh-so-3087-qd-byt-ngay-16-07-2020/",
     "drug_group": "Hướng dẫn chẩn đoán và điều trị tiền đái tháo đường"},
    {"slug": "vnras_qd_1760_byt_dtd_tip_1_tre_em", "provider": "Bộ Y tế — QĐ 1760/QĐ-BYT (bản đăng lại trên vnras.com)",
     "target_dir": "bo_y_te_vn", "start": "<article", "end": ["</article>"],
     "url": "https://vnras.com/huong-dan-chan-doan-va-dieu-tri-benh-dai-thao-duong-typ-1-o-tre-em-va-thanh-thieu-nien-theo-bo-y-te-quyet-dinh-so-1760-qd-byt-ngay-21-06-2024/",
     "drug_group": "Hướng dẫn chẩn đoán và điều trị ĐTĐ típ 1 ở trẻ em và thanh thiếu niên"},
    # ---- Nhà thuốc Pharmacity ----
    {"slug": "pharmacity_cac_loai_thuoc_dieu_tri_tieu_duong_tuyp_2", "provider": "Nhà thuốc Pharmacity", "target_dir": "pharmacity",
     "start": "pmc-content-html", "end": ["Nguồn tham khảo", "Nội dung mang tính chất tham khảo", "self.__next_f"],
     "url": "https://www.pharmacity.vn/cac-loai-thuoc-dieu-tri-tieu-duong-tuyp-2.htm", "drug_group": "Các loại thuốc điều trị tiểu đường tuýp 2"},
    {"slug": "pharmacity_hoat_chat_metformin", "provider": "Nhà thuốc Pharmacity", "target_dir": "pharmacity",
     "start": "pmc-content-html", "end": ["Nguồn tham khảo", "Nội dung mang tính chất tham khảo", "self.__next_f"],
     "url": "https://www.pharmacity.vn/hoat-chat-metformin.htm", "drug_group": "Hoạt chất Metformin"},
    {"slug": "pharmacity_phac_do_dieu_tri_tieu_duong_type_2", "provider": "Nhà thuốc Pharmacity", "target_dir": "pharmacity",
     "start": "pmc-content-html", "end": ["Nguồn tham khảo", "Nội dung mang tính chất tham khảo", "self.__next_f"],
     "url": "https://www.pharmacity.vn/phac-do-dieu-tri-tieu-duong-type-2-hieu-qua.htm", "drug_group": "Phác đồ điều trị tiểu đường type 2"},
    # ---- Bệnh viện Đa khoa Tâm Anh ----
    {"slug": "tamanh_benh_tieu_duong_tuyp_2", "provider": "Bệnh viện Đa khoa Tâm Anh", "target_dir": "tam_anh",
     "start": "XEM HỒ SƠ", "end": ["Hệ thống Bệnh viện", "HỆ THỐNG BỆNH VIỆN", "Nguồn tham khảo"],
     "url": "https://tamanhhospital.vn/benh/tieu-duong-tuyp-2/", "drug_group": "Tiểu đường tuýp 2: nguyên nhân và điều trị"},
    {"slug": "tamanh_nguoi_bi_tieu_duong_tuyp_2_nen_an_gi", "provider": "Bệnh viện Đa khoa Tâm Anh", "target_dir": "tam_anh",
     "start": "XEM HỒ SƠ", "end": ["Hệ thống Bệnh viện", "HỆ THỐNG BỆNH VIỆN", "Nguồn tham khảo"],
     "url": "https://tamanhhospital.vn/nguoi-bi-tieu-duong-tuyp-2-nen-an-gi/", "drug_group": "Chế độ ăn cho người tiểu đường tuýp 2"},
    # ---- Trang bệnh học Long Châu & Vinmec ----
    {"slug": "longchau_benh_tieu_duong_tuyp_2", "provider": "Nhà thuốc FPT Long Châu", "target_dir": "long_chau",
     "url": "https://nhathuoclongchau.com.vn/benh/tieu-duong-tuyp-2.html", "drug_group": "Bệnh học: tiểu đường tuýp 2"},
    {"slug": "longchau_benh_ha_duong_huyet_tieu_duong", "provider": "Nhà thuốc FPT Long Châu", "target_dir": "long_chau",
     "url": "https://nhathuoclongchau.com.vn/benh/ha-duong-huyet-tieu-duong.html", "drug_group": "Bệnh học: hạ đường huyết ở người tiểu đường"},
    {"slug": "vinmec_phat_hien_ha_duong_huyet", "provider": "Hệ thống Y tế Vinmec", "target_dir": "vinmec",
     "url": "https://www.vinmec.com/vie/bai-viet/phat-hien-ha-duong-huyet-o-nguoi-benh-dai-thao-vi", "drug_group": "Phát hiện hạ đường huyết"},
    # ---- Biến chứng, cấp cứu, vận động, thai kỳ, xét nghiệm (bổ sung 12/2026) ----
    {"slug": "vinmec_benh_than_do_dai_thao_duong", "provider": "Hệ thống Y tế Vinmec", "target_dir": "vinmec",
     "url": "https://www.vinmec.com/vie/bai-viet/benh-do-dai-thao-duong-vi", "drug_group": "Biến chứng thận do đái tháo đường"},
    {"slug": "vinmec_cac_giai_doan_benh_than_dai_thao_duong", "provider": "Hệ thống Y tế Vinmec", "target_dir": "vinmec",
     "url": "https://www.vinmec.com/vie/bai-viet/cac-giai-doan-va-dac-diem-cua-benh-dai-thao-duong-vi", "drug_group": "Các giai đoạn bệnh thận đái tháo đường"},
    {"slug": "vinmec_cham_soc_ban_chan_tieu_duong", "provider": "Hệ thống Y tế Vinmec", "target_dir": "vinmec",
     "url": "https://www.vinmec.com/vie/bai-viet/cach-cham-soc-ban-chan-nguoi-benh-tieu-duong-vi", "drug_group": "Chăm sóc bàn chân người bệnh tiểu đường"},
    {"slug": "vinmec_bien_chung_than_kinh_dai_thao_duong", "provider": "Hệ thống Y tế Vinmec", "target_dir": "vinmec",
     "url": "https://www.vinmec.com/vie/bai-viet/canh-giac-bien-chung-kinh-o-benh-nhan-dai-thao-duong-vi", "drug_group": "Biến chứng thần kinh do đái tháo đường"},
    {"slug": "vinmec_nhiem_toan_ceton_dai_thao_duong", "provider": "Hệ thống Y tế Vinmec", "target_dir": "vinmec",
     "url": "https://www.vinmec.com/vie/bai-viet/chan-doan-va-dieu-tri-nhiem-toan-ceton-o-benh-nhan-dai-thao-duong-vi", "drug_group": "Cấp cứu: nhiễm toan ceton"},
    {"slug": "vinmec_hon_me_tang_ap_luc_tham_thau", "provider": "Hệ thống Y tế Vinmec", "target_dir": "vinmec",
     "url": "https://www.vinmec.com/vie/bai-viet/hon-me-tang-ap-luc-tham-thau-do-dai-thao-duong-vi", "drug_group": "Cấp cứu: hôn mê tăng áp lực thẩm thấu"},
    {"slug": "vinmec_bien_chung_tim_mach_tieu_duong", "provider": "Hệ thống Y tế Vinmec", "target_dir": "vinmec",
     "url": "https://www.vinmec.com/vie/bai-viet/cac-bien-chung-tim-mach-tren-benh-nhan-tieu-duong-vi", "drug_group": "Biến chứng tim mạch do tiểu đường"},
    {"slug": "vinmec_che_do_luyen_tap_dai_thao_duong", "provider": "Hệ thống Y tế Vinmec", "target_dir": "vinmec",
     "url": "https://www.vinmec.com/vie/bai-viet/nguoi-bi-tieu-duong-nen-tap-thao-van-dong-nao-cho-phu-hop-vi", "drug_group": "Chế độ luyện tập cho người đái tháo đường"},
    {"slug": "vinmec_dinh_duong_dai_thao_duong_thai_ky", "provider": "Hệ thống Y tế Vinmec", "target_dir": "vinmec",
     "url": "https://www.vinmec.com/vie/bai-viet/dai-thao-duong-thai-ky-va-che-do-dinh-duong-cho-dai-thao-duong-thai-ky-vi", "drug_group": "Dinh dưỡng cho đái tháo đường thai kỳ"},
    {"slug": "tamanh_ban_chan_dai_thao_duong", "provider": "Bệnh viện Đa khoa Tâm Anh", "target_dir": "tam_anh",
     "start": "XEM HỒ SƠ", "end": ["Hệ thống Bệnh viện", "HỆ THỐNG BỆNH VIỆN", "Nguồn tham khảo"],
     "url": "https://tamanhhospital.vn/benh/ban-chan-dai-thao-duong/", "drug_group": "Bàn chân đái tháo đường"},
    {"slug": "tamanh_bai_tap_the_duc_tieu_duong", "provider": "Bệnh viện Đa khoa Tâm Anh", "target_dir": "tam_anh",
     "start": "XEM HỒ SƠ", "end": ["Hệ thống Bệnh viện", "HỆ THỐNG BỆNH VIỆN", "Nguồn tham khảo"],
     "url": "https://tamanhhospital.vn/bai-tap-the-duc-cho-nguoi-tieu-duong/", "drug_group": "Bài tập thể dục cho người tiểu đường"},
    {"slug": "tamanh_xet_nghiem_hba1c", "provider": "Bệnh viện Đa khoa Tâm Anh", "target_dir": "tam_anh",
     "start": "XEM HỒ SƠ", "end": ["Hệ thống Bệnh viện", "HỆ THỐNG BỆNH VIỆN", "Nguồn tham khảo"],
     "url": "https://tamanhhospital.vn/xet-nghiem-hba1c/", "drug_group": "Xét nghiệm HbA1c"},
    {"slug": "tamanh_chi_so_tien_tieu_duong", "provider": "Bệnh viện Đa khoa Tâm Anh", "target_dir": "tam_anh",
     "start": "XEM HỒ SƠ", "end": ["Hệ thống Bệnh viện", "HỆ THỐNG BỆNH VIỆN", "Nguồn tham khảo"],
     "url": "https://tamanhhospital.vn/chi-so-duong-huyet-tien-tieu-duong/", "drug_group": "Chỉ số đường huyết tiền tiểu đường"},
    {"slug": "tamanh_bien_chung_tieu_duong", "provider": "Bệnh viện Đa khoa Tâm Anh", "target_dir": "tam_anh",
     "start": "XEM HỒ SƠ", "end": ["Hệ thống Bệnh viện", "HỆ THỐNG BỆNH VIỆN", "Nguồn tham khảo"],
     "url": "https://tamanhhospital.vn/bien-chung-tieu-duong/", "drug_group": "Tổng quan biến chứng tiểu đường"},
    {"slug": "tamanh_chan_doan_dai_thao_duong_type_1", "provider": "Bệnh viện Đa khoa Tâm Anh", "target_dir": "tam_anh",
     "start": "XEM HỒ SƠ", "end": ["Hệ thống Bệnh viện", "HỆ THỐNG BỆNH VIỆN", "Nguồn tham khảo"],
     "url": "https://tamanhhospital.vn/chan-doan-dai-thao-duong-type-1/", "drug_group": "Chẩn đoán đái tháo đường típ 1"},
    {"slug": "longchau_benh_dai_thao_duong_tong_quan", "provider": "Nhà thuốc FPT Long Châu", "target_dir": "long_chau",
     "url": "https://nhathuoclongchau.com.vn/benh/benh-tieu-duong-289.html", "drug_group": "Bệnh học: đái tháo đường"},
    {"slug": "longchau_6_bien_chung_tieu_duong", "provider": "Nhà thuốc FPT Long Châu", "target_dir": "long_chau",
     "url": "https://nhathuoclongchau.com.vn/bai-viet/6-bien-chung-benh-tieu-duong-thuong-gap-va-cach-phong-ngua.html", "drug_group": "Biến chứng tiểu đường thường gặp"},
    {"slug": "longchau_tien_tieu_duong_co_nguy_hiem_khong", "provider": "Nhà thuốc FPT Long Châu", "target_dir": "long_chau",
     "url": "https://nhathuoclongchau.com.vn/bai-viet/tien-tieu-duong-co-nguy-hiem-khong.html", "drug_group": "Tiền tiểu đường có nguy hiểm không"},
]


def _strip_html(raw_html: str) -> str:
    cleaned = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def crawl_raw_sources() -> List[Dict]:
    LONGCHAU_RAW_DIR.mkdir(parents=True, exist_ok=True)
    VINMEC_RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest_lc = []
    manifest_vm = []
    previous = {m["slug"]: m for d in (LONGCHAU_RAW_DIR, VINMEC_RAW_DIR) if (d / "manifest.json").exists()
                for m in json.loads((d / "manifest.json").read_text(encoding="utf-8"))}

    for item in SOURCES:
        slug = item["slug"]
        out_dir = DOWNLOAD_DIR / item["target_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        html_file = out_dir / f"{slug}.html"
        if html_file.exists():  # đã tải: giữ nguyên để trích dẫn trong curated_triples không lệch
            if slug in previous:
                (manifest_lc if item["target_dir"] == "long_chau" else manifest_vm).append(previous[slug])
            continue
        status_code = None
        extracted_len = 0
        title = ""
        try:
            resp = cffi_requests.get(item["url"], impersonate="chrome124", timeout=20)
            status_code = resp.status_code
            if resp.status_code == 200 and resp.text:
                m = re.search(r"<title[^>]*>(.*?)</title>", resp.text, re.S | re.I)
                title = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
                if "Đường dẫn đã hết hạn" in resp.text:
                    raise ValueError(f"Expired URL detected: {item['url']}")
                html_file.write_text(resp.text, encoding="utf-8")
                extracted_len = len(_strip_html(resp.text))
        except Exception as exc:  # noqa: BLE001
            status_code = f"error: {type(exc).__name__}: {exc}"

        meta = {
            "slug": slug,
            "provider": item["provider"],
            "url": item["url"],
            "title": title,
            "drug_group": item["drug_group"],
            "crawled_at": datetime.now(timezone.utc).isoformat(),
            "status": status_code,
            "raw_file": html_file.name if html_file.exists() else None,
            "extracted_text_chars": extracted_len,
        }
        if item["target_dir"] == "long_chau":
            manifest_lc.append(meta)
        else:
            manifest_vm.append(meta)
        print(f"[{slug}] status={status_code} | title={title[:55]} | chars={extracted_len}")
        time.sleep(0.25)

    (LONGCHAU_RAW_DIR / "manifest.json").write_text(json.dumps(manifest_lc, ensure_ascii=False, indent=2), encoding="utf-8")
    (VINMEC_RAW_DIR / "manifest.json").write_text(json.dumps(manifest_vm, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_lc + manifest_vm


# Trang danh mục (chỉ có tên + giá) và Glucophage 850mg (trùng nội dung bản 500mg) không đưa vào KB
SKIP_KB = {"longchau_danh_muc_thuoc_tri_tieu_duong", "longchau_glucophage_850mg_metformin"}
# Giữ id cũ cho 2 trang đã có trong KB để các "quotes" trong curated_triples.json vẫn khớp
KB_IDS = {"longchau_cac_nhom_thuoc_tieu_duong": "longchau-cac-nhom-thuoc-tieu-duong",
          "vinmec_phac_do_dieu_tri_tieu_duong_type_2": "vinmec-phac-do-dtd-tip-2"}
MAX_SECTION_CHARS = 1200
LC_PRODUCT_FIELDS = [("usage", "Chỉ định"), ("dosage", "Liều dùng"), ("adverseEffect", "Tác dụng phụ"),
                     ("careful", "Chống chỉ định và thận trọng")]


def _fragment_to_lines(fragment: str) -> List[str]:
    """HTML của phần nội dung chính → các dòng văn bản nguyên văn (giữ h2/h3 làm mốc mục)."""
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", fragment, flags=re.S | re.I)
    t = re.sub(r"<h[23][^>]*>", "\n@@H@@", t, flags=re.I)
    t = re.sub(r"<(p|li|br|div|tr|h[1-6])[^>]*>", "\n", t, flags=re.I)
    t = html.unescape(html.unescape(re.sub(r"<[^>]+>", "", t)))  # Long Châu mã hóa thực thể 2 lần (&amp;lt;)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in t.split("\n")]
    return [ln for ln in lines if ln and ln != "@@H@@"]


def _sections(title: str, lines: List[str], prefix: bool = True) -> List[str]:
    """Gom dòng thành mục '## ...', mục dài quá MAX_SECTION_CHARS chia thành '(tiếp n)' theo ranh giới dòng.
    prefix=False: mục con chỉ giữ tiêu đề gốc (tiêu đề bài dài, lặp ở mọi mục sẽ lấn át tìm kiếm từ khóa)."""
    out, heading, buf = [], title, []

    def flush():
        part, n = [], 1
        for ln in buf:
            if part and sum(len(x) for x in part) + len(ln) > MAX_SECTION_CHARS:
                out.append((heading if n == 1 else f"{heading} (tiếp {n})", part))
                part, n = [], n + 1
            part.append(ln)
        if part:
            out.append((heading if n == 1 else f"{heading} (tiếp {n})", part))

    for ln in lines:
        if ln.startswith("@@H@@"):
            flush()
            sub = ln[5:].strip()
            heading, buf = (sub if not prefix or title.endswith(sub) else f"{title} — {sub}"), []
        else:
            buf.append(ln)
    flush()
    return [f"## {h}\n" + "\n".join(p) for h, p in out]


def _next_data(raw_html: str) -> dict:
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', raw_html, re.S)
    return json.loads(m.group(1))["props"]["pageProps"]


JUNK_LINES = {"Facebook", "Twitter", "Pinterest", "WhatsApp", "ĐẶT LỊCH HẸN", "XEM HỒ SƠ", "☰", "Mục lục"}


def extract_main_content(item: Dict, raw_html: str) -> Tuple[str, List[str]]:
    """Chỉ lấy phần nội dung chuyên môn (bỏ menu, bình luận hỏi giá, quiz, danh sách bệnh viện)."""
    if item.get("start"):  # trang có mốc đầu/cuối của phần bài viết (vnras, Pharmacity, Tâm Anh)
        start = raw_html.find(item["start"])
        ends = [e for e in (raw_html.find(m, start) for m in item["end"]) if e > 0] if start >= 0 else []
        if not ends:
            raise ValueError(f"{item['slug']}: không thấy mốc nội dung, trang đã đổi cấu trúc?")
        title = html.unescape(re.sub(r"<[^>]+>", "", re.search(r"<h1[^>]*>(.*?)</h1>", raw_html, re.S).group(1))).strip()
        fragment = raw_html[start:min(ends)].split(">", 1)[1]
        fragment = re.sub(r"<script\b(?:(?!</script>).)*\Z", "", fragment, flags=re.S)  # bỏ thẻ script bị cắt dở ở cuối
        lines = [ln for ln in _fragment_to_lines(fragment) if ln not in JUNK_LINES]
        return title, _sections(title, lines, prefix=False)
    if item["target_dir"] == "vinmec":
        start = raw_html.find('class="post-detail"')
        end = raw_html.find("Để đặt lịch khám", start)
        fragment = raw_html[start:end if end > 0 else None]
        title = re.search(r"<h1[^>]*>(.*?)</h1>", fragment, re.S).group(1)
        title = html.unescape(re.sub(r"<[^>]+>|\s+", " ", title)).strip()
        lines = _fragment_to_lines(fragment.split("</h1>", 1)[1])
        lines = [ln for ln in lines if ln not in ("☰", "Mục lục")]
        return title, _sections(title, lines, prefix=False)
    pp = _next_data(raw_html)
    if isinstance(pp.get("data"), dict) and "symptom" in pp["data"]:  # trang bệnh học Long Châu
        d = pp["data"]
        blocks = []
        for key in ("overview", "symptom", "aetiologies", "risk", "diagnoseAndTreaty", "livingAndPreventive"):
            if isinstance(d.get(key), str) and d[key].strip():
                blocks += _sections(d["name"], _fragment_to_lines(d[key]), prefix=False)
        return d["name"], blocks
    if "detail" in pp:  # bài viết Long Châu
        d = pp["detail"]["data"]
        return d["name"], _sections(d["name"], _fragment_to_lines(d["description"]), prefix=False)
    p, c = pp["product"], pp["content"]
    title = p.get("name") or p["webName"]  # tên ngắn (vd. "Glucophage 500mg") cho tiêu đề mục
    head = [f"Thành phần: " + ", ".join(f"{i['name']} {i.get('shortDescription') or ''}".strip() for i in p["ingredient"]),
            f"Dạng bào chế: {p.get('dosageForm', '')}", f"Số đăng ký: {p.get('registNum', '')}",
            f"Nhà sản xuất: {p.get('manufactor', '')}", f"Chống chỉ định (tóm tắt): {p.get('contraindication', '')}"]
    blocks = _sections(f"{title} — Thông tin chung", head)
    for key, label in LC_PRODUCT_FIELDS:
        text = c.get(key) or p.get(key)
        if text:
            blocks += _sections(f"{title} — {label}", _fragment_to_lines(text))
    return title, blocks


def write_clean_sources() -> List[str]:
    """Raw HTML trong data/download → Markdown nội dung chính (nguyên văn, có link gốc) trong kb_sources/."""
    written = []
    for item in SOURCES:
        if item["slug"] in SKIP_KB:
            continue
        raw_dir = DOWNLOAD_DIR / item["target_dir"]
        raw_html = (raw_dir / f"{item['slug']}.html").read_text(encoding="utf-8")
        title, blocks = extract_main_content(item, raw_html)
        doc_id = KB_IDS.get(item["slug"], item["slug"].replace("_", "-"))
        body = (f"---\nid: {doc_id}\ntitle: {title} ({item['provider']})\n"
                f"source: {item['provider']} — trang gốc\nurl: {item['url']}\n---\n# {title}\n\n" + "\n\n".join(blocks))
        (KB_OUT_DIR / f"{doc_id}.md").write_text(body + "\n", encoding="utf-8")
        written.append(doc_id)
    print("Đã trích nội dung chính:", ", ".join(written))
    return written


if __name__ == "__main__":
    crawl_raw_sources()
    write_clean_sources()
