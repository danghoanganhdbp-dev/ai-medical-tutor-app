"""Chiến dịch Thực hành Ngoại V1 (25/12 – 30/12/2026) — Gamified 80/20 High-Friction Event Engine."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from src.constitution import SAFETY_DISCLAIMER
from src.knowledge import KnowledgeEngine
from src.storage import HybridStorage, utc_now_iso

EVENT_PREF_KEY = "event_ngoai_v1_progress_json"
EVENT_SYNC_SCHEMA = "EVENT_SYNC_V1"
EVENT_START_DATE = "2026-12-25"
EVENT_EXAM_DATE = "2026-12-30"

RANK_TIERS: List[tuple[int, str, str]] = [
    (0, "Lv.1 · Thực tập sinh Ngoại", "Khởi động phản xạ lâm sàng"),
    (350, "Lv.2 · Sinh viên Trực cấp cứu", "Bắt đầu thuộc mốc giải phẫu & khám nhanh"),
    (800, "Lv.3 · Bác sĩ Buồng bệnh", "Nắm chắc lõi 20% triệu chứng & cơ chế"),
    (1350, "Lv.4 · Nội trú Ngoại khoa", "Phản xạ sắc bén trước câu hỏi phụ"),
    (1950, "Lv.5 · Phẫu thuật viên Chính", "Biện luận đa khoa không sập bẫy"),
    (2550, "Lv.6 · Chiến thần Lâm sàng 30/12", "Sẵn sàng bốc bất kỳ đề nào"),
]


EVENT_DAYS: List[Dict[str, Any]] = [
    {
        "day_index": 1,
        "date": "2026-12-25",
        "day_label": "Ngày 1 · 25/12",
        "dept_code": "BM1",
        "dept_name": "BM1 — Chấn thương Chỉnh hình",
        "badge_name": "Huy hiệu Xương Khớp",
        "boss_name": "BOSS BM1: Giáo sư Chấn thương (Bẫy Mốc xương & Chèn ép khoang)",
        "summary": "Nặng nhất đề cương: 11 LT, 12 TH, 77 câu hỏi phụ + Đề 1–8, 14–16.",
        "kb_queries": [
            "Đại cương gãy xương",
            "Gãy cổ xương đùi",
            "Gãy thân 2 xương cẳng chân",
            "Trật khớp vai",
        ],
        "quests": [
            {
                "id": "d1_q1",
                "part": 1,
                "kind": "exam",
                "title": "Ải 1: Khám Chi, Mốc Xương & 4 Dây Thần Kinh",
                "duration_min": 20,
                "xp": 120,
                "core_20": [
                    "Thứ tự khám chi: Nhìn – Sờ – Đo – Vận động + Mạch – Thần kinh ngoại vi.",
                    "Chi trên: Mỏm trên LC, mỏm trên ròng rọc, mỏm khuỷu -> Đường & Tam giác Hueter (gấp 90°); đài quay, hố lào, mỏm trâm quay; đo tuyệt đối vs tương đối.",
                    "Chi dưới: GCTT, MCL, ụ ngồi -> Đường Nelaton-Rose, Peter, Schmoeker, Tam giác Bryant; trục thẳng/nghiêng; đo tuyệt đối vs tương đối xương đùi & chày.",
                    "Nghiệm pháp khớp: Bập bềnh xương bánh chè, há khớp, ngăn kéo (vs Lachman), phím đàn, lò xo, ổ khớp trống, nhát rìu.",
                    "4 dây TK hay hỏi nhất: Quay (rũ cổ tay), Giữa (bàn tay khỉ), Trụ (vuốt trụ), Hông khoeo ngoài (không gấp mu chân).",
                    "Kéo liên tục (4 vị trí xuyên đinh + hướng kéo) & 5 loại bó bột + theo dõi chèn ép bột.",
                ],
                "friction_traps": [
                    "Tại sao tràn dịch gối quá nhiều lại không làm được DH bập bềnh xương bánh chè?",
                    "Bản chất của Nelaton-Rose, Peter, Schmoeker, Bryant thực ra đều để kiểm tra 1 thứ gì?",
                    "Chiều dài tuyệt đối vs tương đối khác nhau thế nào trong gãy cổ xương đùi vs sai khớp háng?",
                ],
                "kb_query": "Đại cương gãy xương",
            },
            {
                "id": "d1_q2",
                "part": 2,
                "kind": "mechanism",
                "title": "Ải 2: 20% Lõi Mặt Bệnh & Cơ Chế Di Lệch – CEK",
                "duration_min": 25,
                "xp": 150,
                "core_20": [
                    "3 DH chắc chắn gãy xương (biến dạng, cử động bất thường, lạo xạo) vs 3 DH không chắc chắn.",
                    "Di lệch điển hình do lực cơ: Gãy xương đòn (ức-đòn-chũm vs delta), Pouteau-Colles (lưỡi lê/lưng dĩa), Thân đùi (quai lồi), Thân 2 xương cẳng chân (gập góc mở ra ngoài–sau).",
                    "Gãy 1/3 dưới xương cẳng chân: xương hình tròn + phần mềm chủ yếu là gân -> dễ gãy & chậm liền.",
                    "Hoại tử vô mạch chỏm: Gãy cổ xương đùi (và xương thuyền, xương sên) do mạch nuôi nghèo nàn.",
                    "Vòng xoắn bệnh sinh Hội chứng Chèn ép khoang (CEK): tăng áp lực khoang -> tắc TM -> tăng tính thấm -> phù nề -> tắc ĐM -> hoại tử cơ.",
                    "Phân biệt Sai khớp háng thể chậu (khép–xoay trong–gấp nhẹ) vs Gãy cổ xương đùi (khép–xoay ngoài).",
                    "Phân biệt CEK vs Tắc mạch vs Đau gãy xương đơn thuần; ngưỡng áp lực mổ cấp cứu CEK.",
                ],
                "friction_traps": [
                    "Tại sao khớp vai hay bị sai nhất và hay gặp thể ra trước – vào trong?",
                    "Tại sao gãy thân xương đùi hoặc xương bánh chè có thể KHÔNG sờ thấy lạo xạo xương?",
                    "Gãy 1/3 giữa thân xương cánh tay phải khám ngay dây TK nào, kiểm tra 3 động tác gì?",
                ],
                "kb_query": "Gãy thân 2 xương cẳng chân",
            },
            {
                "id": "d1_q3",
                "part": 3,
                "kind": "boss",
                "title": "Ải 3 (BOSS): Vấn Đáp Thực Chiến Đề 1–8 & 14–16",
                "duration_min": 20,
                "xp": 200,
                "core_20": [
                    "Mô phỏng bốc 1 câu LT (gãy đòn / Pouteau-Colles / cổ đùi / thân đùi / cẳng chân / sai khớp vai–khuỷu–háng) + 1 thao tác khám + 3 câu hỏi phụ xoáy cơ chế.",
                    "Phân độ gãy xương hở theo Gustilo (I, II, IIIA, IIIB, IIIC).",
                    "So sánh Monteggia vs Galeazzi vs Pouteau-Colles.",
                ],
                "friction_traps": [
                    "Bẫy: Bệnh nhân gãy 2 xương cẳng chân đau dữ dội dù đã bất động và dùng giảm đau -> xử trí tối khẩn gì?",
                    "Bẫy: Tại sao gãy thân xương đùi ở trẻ em ưu tiên điều trị bảo tồn?",
                    "Bẫy: Tại sao xuyên đinh đầu trên xương chày phải xuyên từ ngoài vào trong?",
                ],
                "kb_query": "Trật khớp háng",
            },
        ],
    },
    {
        "day_index": 2,
        "date": "2026-12-26",
        "day_label": "Ngày 2 · 26/12",
        "dept_code": "BM2",
        "dept_name": "BM2 — Phẫu thuật Bụng (Tiêu hóa)",
        "badge_name": "Huy hiệu Bụng Cấp Cứu",
        "boss_name": "BOSS BM2: Trưởng khoa Tiêu hóa (Bẫy Điểm đau, Vàng da & Kehr)",
        "summary": "12 câu TH + 119 câu hỏi phụ xoáy cực sâu vào cơ chế điểm đau, vàng da, tắc ruột & Kehr.",
        "kb_queries": [
            "Viêm ruột thừa cấp",
            "Tắc ruột non",
            "Sỏi ống mật chủ",
            "Dẫn lưu Kehr",
        ],
        "quests": [
            {
                "id": "d2_q1",
                "part": 1,
                "kind": "exam",
                "title": "Ải 1: Phân Khu Bụng, Điểm Đau & Nghiệm Pháp Vàng",
                "duration_min": 20,
                "xp": 120,
                "core_20": [
                    "Phân chia ổ bụng (4 vùng & 9 vùng), đối chiếu tạng, các khoang phúc mạc (ứng dụng đặt dẫn lưu).",
                    "Điểm đau VRTC: McBurney, Lanz, Clado; nghiệm pháp Rovsing, Obrastzov (VRT sau manh tràng).",
                    "Điểm đau gan–mật–tụy: Điểm túi mật, DH Murphy, chiều cao gan 3 đường gõ, tam giác Chauffard-Rivet, Mayo-Robson, điểm sườn lưng.",
                    "Khám vàng da (nguyên tắc so sánh đối chiếu, phân biệt Caroten vs tắc mật); khám túi mật to vs u thành bụng.",
                    "Phúc mạc & Tắc ruột: Blumberg (cảm ứng PM), phản ứng cơ thành bụng, bụng cứng như gỗ, DH rắn bò.",
                    "Thủ thuật: Dẫn lưu Kehr (mục đích, theo dõi, kẹp, rút, <7 ngày không bơm rửa), Thụt tháo (tư thế, độ sâu canyl, CCĐ), Rửa dạ dày.",
                ],
                "friction_traps": [
                    "Tại sao đường McBurney lại KHÔNG đi qua điểm McBurney?",
                    "Cơ chế DH Murphy, Rovsing, Obrastzov khác nhau thế nào?",
                    "Tại sao < 7 ngày sau mổ tuyệt đối không được bơm rửa dẫn lưu Kehr?",
                ],
                "kb_query": "Dẫn lưu Kehr",
            },
            {
                "id": "d2_q2",
                "part": 2,
                "kind": "mechanism",
                "title": "Ải 2: 20% Lõi Cấp Cứu Bụng & Cơ Chế Bệnh Sinh",
                "duration_min": 25,
                "xp": 150,
                "core_20": [
                    "VRTC: VPMRT 1 thì – 2 thì – 3 thì; đám quánh vs áp xe ruột thừa.",
                    "Thủng ổ loét DD-TT: Đau như dao đâm, bụng cứng như gỗ, mất vùng đục trước gan, liềm hơi dưới hoành (+ các trường hợp có liềm hơi mà KHÔNG thủng tạng rỗng).",
                    "Tắc ruột cơ học: Cao vs Thấp; Do bít (đau cơn do tăng nhu động) vs Do thắt (đau liên tục do thiếu máu/hoại tử); hình ảnh XQ mức nước–hơi.",
                    "Sỏi OMC vs U đầu tụy: Tam chứng Charcot (đau–sốt–vàng da), định luật Courvoisier-Terrier, tại sao sỏi OMC vàng sậm từng đợt còn u đầu tụy vàng rơm tăng dần.",
                    "Tại sao vàng da tắc mật hay có rối loạn đông máu (thiếu muối mật -> giảm hấp thu Vit K -> thiếu II, VII, IX, X).",
                    "Chảy máu trong ổ bụng vs XHTH vs VPM: tại sao máu chọc hút ổ bụng KHÔNG đông (tiêu fibrin của phúc mạc + cọ xát quai ruột).",
                ],
                "friction_traps": [
                    "Phân biệt cơ chế cảm ứng phúc mạc (Blumberg) và phản ứng cơ thành bụng?",
                    "Sỏi túi mật đơn thuần có gây vàng da không? Khi nào thì có?",
                    "Bilirubin tự do khác Bilirubin liên hợp ở điểm nào (ứng dụng phân biệt vàng da trước/tại/sau gan)?",
                ],
                "kb_query": "Sỏi ống mật chủ",
            },
            {
                "id": "d2_q3",
                "part": 3,
                "kind": "boss",
                "title": "Ải 3 (BOSS): Vấn Đáp Cấp Cứu Bụng & Bẫy 119 Câu Phụ",
                "duration_min": 20,
                "xp": 200,
                "core_20": [
                    "Tình huống tổng hợp: Đau HCP (chẩn đoán phân biệt 5 nhóm bệnh), Vàng da tắc mật, Tắc ruột cao vs thấp, Thủng tạng rỗng, Chấn thương bụng kín vỡ lách.",
                    "Điều kiện rút dẫn lưu Kehr & giải thích vì sao BN ổn định lại ăn ngon miệng.",
                    "Thoát vị bẹn nghẹt & Trĩ hỗn hợp / Rò hậu môn (mặt bệnh thi).",
                ],
                "friction_traps": [
                    "Bẫy: Tiêu chuẩn vàng chẩn đoán chảy máu trong ổ bụng là gì?",
                    "Bẫy: Khi nào thì được kẹp thử Kehr và kẹp trong bao lâu?",
                    "Bẫy: Biến chứng nguy hiểm nhất của thụt tháo là gì và chống chỉ định trong bệnh nào?",
                ],
                "kb_query": "Tắc ruột non",
            },
        ],
    },
    {
        "day_index": 3,
        "date": "2026-12-27",
        "day_label": "Ngày 3 · 27/12",
        "dept_code": "BM7",
        "dept_name": "BM7 — Phẫu thuật Tiết niệu",
        "badge_name": "Huy hiệu Tiết Niệu",
        "boss_name": "BOSS BM7: Chủ nhiệm Khoa Tiết niệu (Bẫy Sỏi, BPH & CTNĐ)",
        "summary": "21 câu LT/TH + 60 câu hỏi phụ: Sỏi tiết niệu, UPĐLTTTL, U thận/BQ, CTNĐ trước–sau, Sonde & DL.",
        "kb_queries": [
            "Cơn đau quặn thận",
            "Tăng sản lành tính tuyến tiền liệt",
            "Chấn thương niệu đạo trước",
            "Thủ thuật tiết niệu",
        ],
        "quests": [
            {
                "id": "d3_q1",
                "part": 1,
                "kind": "exam",
                "title": "Ải 1: Khám Thận – Bìu – TLT & Hệ Thống Sonde / Dẫn Lưu",
                "duration_min": 20,
                "xp": 120,
                "core_20": [
                    "Xác định hố thận, DH chạm thắt lưng (+), DH bập bềnh thận (+) -> phân biệt thận to với u trong/sau phúc mạc khác.",
                    "3 điểm niệu quản (trên, giữa, dưới — khám điểm NQ dưới qua thăm trực tràng/âm đạo).",
                    "Nghiệm pháp 3 cốc (đầu bãi/niệu đạo, cuối bãi/bàng quang, toàn bãi/thận–niệu quản hoặc chảy máu nhiều ở BQ).",
                    "Khám bìu: DH ba động, DH soi đèn pin (TDMTH vs nang nước thừng tinh vs thoát vị bẹn bìu).",
                    "Cầu bàng quang (phân biệt bí đái vs cổ trướng vs vô niệu) & thăm TLT qua trực tràng.",
                    "Thủ thuật: Đặt sonde tiểu nam/nữ (CĐ, CCĐ tuyệt đối trong đứt niệu đạo), kiểm tra sonde thông; Sonde JJ; DL hố thận/cạnh thận; Tiêu chuẩn phim UIV & phân độ giãn đài bể thận.",
                ],
                "friction_traps": [
                    "Ở tư thế đứng, cổ bàng quang có phải vị trí thấp nhất của bàng quang không?",
                    "Có khi nào đái máu toàn bãi mà KHÔNG phải tổn thương đường tiết niệu trên?",
                    "Nang nước thừng tinh có phải tràn dịch màng tinh hoàn không? Phân biệt bằng cách nào?",
                ],
                "kb_query": "Thủ thuật tiết niệu",
            },
            {
                "id": "d3_q2",
                "part": 2,
                "kind": "mechanism",
                "title": "Ải 2: 20% Lõi Bệnh Tiết Niệu & Cơ Chế CĐQT – GTMT – BPH",
                "duration_min": 25,
                "xp": 150,
                "core_20": [
                    "3 chỗ hẹp giải phẫu của niệu quản -> vị trí sỏi hay dừng nhất & cơ chế CĐQT lan ra trước, xuống bẹn/CQSD cùng bên (chung rễ T11–L2).",
                    "Cơ chế hình thành sỏi (ứ trệ, nhiễm khuẩn, rối loạn chuyển hóa) & biến chứng sỏi NQ 1 bên vs 2 bên.",
                    "UPĐLTTTL (BPH): 3 giai đoạn -> căn cứ QUAN TRỌNG NHẤT chẩn đoán giai đoạn 3 (nước tiểu tồn dư/giãn đài bể thận/suy thận); phân biệt BPH vs K TLT (PSA & thăm trực tràng).",
                    "Bảng so sánh Chấn thương niệu đạo TRƯỚC (ngã xoạc chân, tụ máu cánh bướm, chảy máu miệng sáo) vs SAU (vỡ khung chậu, cầu bàng quang, TLT bị đẩy lên cao).",
                    "Giãn tĩnh mạch tinh (GTMT): Tại sao 85–90% gặp bên TRÁI (đổ vuông góc vào TM thận trái + hiệu ứng kẹp hạt dẻ).",
                    "Phân biệt Thận mất chức năng vs Suy thận; tại sao suy thận có khi vẫn mổ sỏi thận cấp cứu.",
                ],
                "friction_traps": [
                    "Phân biệt cơn đau quặn thận và cơn đau quặn gan trong 30 giây?",
                    "Tại sao kháng sinh nhóm Quinolon lại là lựa chọn kinh điển cho nhiễm khuẩn tiết niệu?",
                    "Triệu chứng cơ năng nào là của bản thân sỏi tiết niệu, triệu chứng nào là của BIẾN CHỨNG sỏi?",
                ],
                "kb_query": "Cơn đau quặn thận",
            },
            {
                "id": "d3_q3",
                "part": 3,
                "kind": "boss",
                "title": "Ải 3 (BOSS): Vấn Đáp Sỏi – BPH – U Thận/BQ – CTNĐ",
                "duration_min": 20,
                "xp": 200,
                "core_20": [
                    "Bốc câu chuẩn đề cương BM7: Nêu triệu chứng LS + CLS và chỉ ra 1 triệu chứng QUAN TRỌNG NHẤT (LS & CLS) cho từng mặt bệnh: Sỏi TN, U BQ, U thận, GTMT, TDMTH, BPH, CTNĐ.",
                    "Chăm sóc bệnh nhân sau phẫu thuật tiết niệu & nhận biết suy thận cấp sau mổ.",
                ],
                "friction_traps": [
                    "Bẫy: Trên phim XQ không chuẩn bị, bóng cản quang vùng bàng quang cần phân biệt với những gì?",
                    "Bẫy: Chỉ định cắt thận trong những trường hợp nào?",
                    "Bẫy: Phân biệt bí đái thường và bí đái do BPH?",
                ],
                "kb_query": "Tăng sản lành tính tuyến tiền liệt",
            },
        ],
    },
    {
        "day_index": 4,
        "date": "2026-12-28",
        "day_label": "Ngày 4 · 28/12",
        "dept_code": "BM9",
        "dept_name": "BM9 — Phẫu thuật Thần kinh",
        "badge_name": "Huy hiệu Thần Kinh",
        "boss_name": "BOSS BM9: Chuyên gia Sọ não & Cột sống (Bẫy Glasgow, Dây VII & TVĐĐ)",
        "summary": "105 câu hỏi phụ + bộ BM9 Duykiller: CTSN, Máu tụ nội sọ, CTCS-TS, TVĐĐ CSTL.",
        "kb_queries": [
            "QTCM khám CTSN",
            "Máu tụ NMC",
            "TVĐĐ CSTL",
            "Chấn thương CS-TS",
        ],
        "quests": [
            {
                "id": "d4_q1",
                "part": 1,
                "kind": "exam",
                "title": "Ải 1: Khám CTSN (Glasgow, Nền sọ, Dây VII) & Khám TVĐĐ",
                "duration_min": 20,
                "xp": 120,
                "core_20": [
                    "Thang điểm Glasgow (người lớn & trẻ < 7 tuổi), ưu/nhược điểm, thang điểm FOUR; chỉ định chụp CT lại (GCS giảm >= 2 điểm hoặc tiến triển chậm).",
                    "Khám vỡ nền sọ: Trước (mắt gấu trúc vs kính râm, chảy máu/DNT mũi), Giữa (chảy máu/DNT tai, liệt VII), Sau (vết bầm Battle).",
                    "Khám dây VII (vận động mặt + Charles Bell + vị giác 2/3 trước lưỡi) & phân biệt Liệt VII TW vs VII NV.",
                    "Khám HC màng não (cứng gáy, Kernig, Brudzinski) & Khám tổn thương bó tháp (Babinski, Rossolimo, Hoffmann, Tromner).",
                    "Khám TVĐĐ CSTL: Lasègue, Wassermann, Schöber, phản xạ gân gót (S1) & gân tứ đầu (L4), đứng gót (L5) & đứng mũi chân (S1).",
                    "Phân độ sức cơ (0–5) vs phân độ liệt (Henry); chăm sóc sau mổ TVĐĐ & quy tắc kẹp sonde tiểu 4–6h/lần.",
                ],
                "friction_traps": [
                    "Phân biệt mắt gấu trúc (vỡ nền sọ trước) và dấu hiệu kính râm (chấn thương phần mềm hốc mắt)?",
                    "Tại sao máu chảy qua mũi trong vỡ nền sọ lại KHÔNG đông?",
                    "Vì sao BN sau mổ TVĐĐ L4–L5 phải kẹp sonde tiểu 4–6 giờ rồi mới nhả 1 lần?",
                ],
                "kb_query": "QTCM khám CTSN",
            },
            {
                "id": "d4_q2",
                "part": 2,
                "kind": "mechanism",
                "title": "Ải 2: 20% Lõi CTSN – TVĐĐ & Cơ Chế Khoảng Tỉnh, Tụt Kẹt",
                "duration_min": 25,
                "xp": 150,
                "core_20": [
                    "Cơ chế khoảng tỉnh (điển hình vs không điển hình); tại sao có máu tụ NMC không có khoảng tỉnh ('mê–tỉnh'); khoảng tỉnh dài tốt hay xấu?",
                    "Cơ chế tụt kẹt thùy thái dương qua khe lều tiểu não: chèn dây III (giãn đồng tử cùng bên) + cuống đại não (liệt nửa người đối bên) + thân não (Tam chứng Cushing).",
                    "Cơ chế phản xạ đồng tử (dây III phó giao cảm co vs giao cảm cổ giãn).",
                    "Hình ảnh CLVT: NMC (thấu kính 2 mặt lồi), DMC (hình liềm), DMN (tăng tỷ trọng rãnh cuộn não/bể nền).",
                    "CTSN mở (tổn thương rách màng cứng -> biến chứng nguy hiểm nhất là nhiễm trùng não–màng não).",
                    "TVĐĐ CSTL: Quy luật xung đột đĩa–rễ (L4–L5 chèn rễ L5; L5–S1 chèn rễ S1), Tam chứng Barr trên XQ, 4 giai đoạn Arseni K. (1973), Hội chứng đuôi ngựa.",
                    "CTCS-TS: Quy tắc tương ứng mỏm gai – khoanh tủy (Cổ +1, Ngực trên +2, Ngực dưới +3); Chấn động tủy vs Sốc tủy vs Choáng tủy.",
                ],
                "friction_traps": [
                    "Xẹp đốt sống D10 thì khoanh đoạn tủy nào bị tổn thương?",
                    "Phân biệt liệt trung ương (cứng) và liệt ngoại vi (mềm) theo cơ chế giải phẫu?",
                    "Phân biệt đau do TVĐĐ và đau do viêm dây thần kinh tọa?",
                ],
                "kb_query": "Máu tụ NMC",
            },
            {
                "id": "d4_q3",
                "part": 3,
                "kind": "boss",
                "title": "Ải 3 (BOSS): Vấn Đáp Sọ Não – Cột Sống & Xử Trí Cấp Cứu",
                "duration_min": 20,
                "xp": 200,
                "core_20": [
                    "CTSN khi nào mổ, khi nào không mổ, theo dõi điều gì quan trọng nhất?",
                    "Vận chuyển BN chấn thương cột sống cổ phải chú ý nhất điều gì & cần mang theo gì?",
                    "BN tri giác ổn nhưng ùn tắc đường thở -> xử trí thế nào?",
                    "Phân biệt Lao cột sống vs TVĐĐ; Ngất vs Hôn mê.",
                ],
                "friction_traps": [
                    "Bẫy: Có khi nào chỉ có máu tụ NMC một bên mà bị liệt nửa người CÙNG bên không (hiện tượng Kernohan)?",
                    "Bẫy: Điều quan tâm đầu tiên khi khám 1 BN bị chấn động não là gì?",
                    "Bẫy: Chọc DNT ở vị trí nào, tư thế BN ra sao, áp lực DNT bình thường bao nhiêu?",
                ],
                "kb_query": "TVĐĐ CSTL",
            },
        ],
    },
    {
        "day_index": 5,
        "date": "2026-12-29",
        "day_label": "Ngày 5 · 29/12",
        "dept_code": "BM12+BM5",
        "dept_name": "BM12 (Lồng ngực – Tim mạch) + BM5 (Gây mê Hồi sức)",
        "badge_name": "Huy hiệu Lồng Ngực & Hồi Sức",
        "boss_name": "BOSS BM12+5: Tổ hợp Lồng ngực – Tuyến giáp – Cấp cứu Ngừng tim",
        "summary": "BM12 (20 TH + 77 câu phụ + 20 câu bốc thi) + BM5 (5 LT ngừng tim & gây tê, Đề 9–13).",
        "kb_queries": [
            "Chấn thương, vết thương ngực",
            "Basedow",
            "Ung thư phổi",
            "K vú",
        ],
        "quests": [
            {
                "id": "d5_q1",
                "part": 1,
                "kind": "exam",
                "title": "Ải 1: Dẫn Lưu KMP, Khám Tuyến Giáp – Vú & Xử Trí MSĐĐ",
                "duration_min": 20,
                "xp": 120,
                "core_20": [
                    "Dẫn lưu kín KMP: 6 yêu cầu ống DL (to, dài, cứng, trong suốt, trơn, đi trong); nguyên tắc Kín – Một chiều – Vô trùng; vị trí đặt (khí KLS II ĐGĐ, dịch KLS V–VI đường nách giữa/sau).",
                    "Áp lực hút (-20 đến -40 cmH2O, bình thấp hơn ngực 60–70 cm, cách đổi mmHg <-> cmH2O); kiểm tra hở/tắc ống; 4 tiêu chuẩn & nguyên tắc rút DL (nhanh, dứt khoát, một thì).",
                    "Xử trí Mảng sườn di động (MSĐĐ) ngoài đường không có băng -> ấn tay giữ, độn bông gạc băng ép cố định.",
                    "Khám tuyến giáp: Tư thế BN, thao tác quan trọng nhất (cho BN nuốt), khám run tay, khám DH mắt Basedow, phân biệt khối u vùng cổ (nang bẩm sinh, hạch, u phần mềm, khối giả).",
                    "Khám vú: phân biệt u xơ vú vs u nang vú vs K vú giai đoạn sớm; chụp vú tia mềm (hạ điện áp 50%) & FNA.",
                ],
                "friction_traps": [
                    "Tại sao bình dẫn lưu phải đặt thấp hơn giường 60–70 cm và áp lực hút không vượt quá -60 cmH2O?",
                    "Tại sao đang dẫn lưu KMP không được tự ý vận chuyển BN khi chưa kẹp đúng nguyên tắc?",
                    "Làm sao biết ống dẫn lưu KMP đang thông tốt hay bị tắc?",
                ],
                "kb_query": "Chấn thương, vết thương ngực",
            },
            {
                "id": "d5_q2",
                "part": 2,
                "kind": "mechanism",
                "title": "Ải 2: 20% Lõi Lồng Ngực – Giáp & Cơ Chế MSĐĐ – Tetani – Basedow",
                "duration_min": 25,
                "xp": 150,
                "core_20": [
                    "Rối loạn SLB trong MSĐĐ (và vết thương ngực hở): Hô hấp đảo chiều + Lắc lư trung thất -> thiếu O2, ứ CO2, xoắn mạch lớn, ngừng tim phản xạ.",
                    "K phổi: HC Pierre-Marie (tăng sinh xương dài, ngón dùi trống, móng mặt kính đồng hồ), HC cận u, 2 nhóm CLS (chẩn đoán u vs giai đoạn), nguyên lý PET/CT.",
                    "U trung thất: HC trung thất trước trên (chèn TM chủ trên, khí quản) vs trung thất sau (chèn TK giao cảm Claude Bernard-Horner, thực quản).",
                    "Basedow & Bướu giáp: Tiêu chuẩn chẩn đoán Basedow, XN miễn dịch (TRAb, TPO-Ab, TSI), cơ chế tiếng thổi liên tục tại tuyến giáp, chỉ định mổ bướu giáp đơn thuần.",
                    "Biến chứng sau mổ tuyến giáp: Chảy máu chèn khí quản, tổn thương dây TK quặt ngược (liệt dây thanh -> suy hô hấp cấp), cơn Tetani (hạ Ca2+ do tổn thương cận giáp -> DH bàn tay nữ hộ sinh / Chvostek).",
                    "Mạch máu: Giãn TM nông chi dưới, Phồng ĐM vs Thông ĐTM ngoại vi (rung miu & tiếng thổi liên tục).",
                ],
                "friction_traps": [
                    "Tại sao tổn thương dây thần kinh quặt ngược lại gây suy hô hấp cấp?",
                    "Cơ chế dấu hiệu bàn tay nữ hộ sinh (Trousseau) và Chvostek sau mổ tuyến giáp?",
                    "Tại sao chảy máu lại gây mạch nhanh, huyết áp tụt (vai trò thụ cảm thể áp lực xoang cảnh & quai ĐM chủ)?",
                ],
                "kb_query": "Basedow",
            },
            {
                "id": "d5_q3",
                "part": 3,
                "kind": "boss",
                "title": "Ải 3 (BOSS): BM5 Gây Mê Hồi Sức + 20 Câu Bốc Thi BM12",
                "duration_min": 20,
                "xp": 200,
                "core_20": [
                    "BM5 — Ngừng tim: 4 nhóm nguyên nhân (tim mạch, tuần hoàn, hô hấp, chuyển hóa/thuốc/điện giật) + triệu chứng lâm sàng (mất ý thức, ngừng thở, mất mạch cảnh/bẹn, đồng tử giãn).",
                    "BM5 — Nguyên tắc hồi sinh tim phổi ('Chuỗi sống còn' 5 mắt xích).",
                    "BM5 — Gây tê: Định nghĩa, phân loại PP gây tê (tại chỗ vs tê vùng), phân loại thuốc tê (ester vs amid), chỉ định & chống chỉ định.",
                    "BM5 — Tai biến gây tê & Xử trí ngộ độc thuốc tê (ngừng tiêm, O2, chống co giật benzodiazepin/barbiturat, hồi sức tim mạch).",
                    "Bốc 1 câu trong 20 câu BM12 + 1 câu BM5 (Đề 9–13 Duykiller).",
                ],
                "friction_traps": [
                    "Bẫy BM5: BN đang tiêm thuốc tê đột ngột co giật, tụt huyết áp -> 3 việc làm ĐẦU TIÊN theo đúng thứ tự?",
                    "Bẫy BM12: BN chấn thương ngực–bụng phối hợp, điều đầu tiên bác sĩ gây mê nghĩ đến là gì?",
                    "Bẫy BM12: Khi nào chỉ định phẫu thuật nội soi lồng ngực (VATS) trong CTNK?",
                ],
                "kb_query": "Ung thư phổi",
            },
        ],
    },
    {
        "day_index": 6,
        "date": "2026-12-30",
        "day_label": "Ngày 6 · 30/12 (NGÀY THI)",
        "dept_code": "FINAL",
        "dept_name": "CHUNG KẾT — Rà Soát 6 Khoa & Bốc Đề Giả Lập",
        "badge_name": "Vương Miện Chiến Thần 30/12",
        "boss_name": "FINAL BOSS: Hội Đồng Thi Lâm Sàng Ngoại Vòng 1",
        "summary": "Không học nhồi mới — chỉ kích hoạt trí nhớ tốc độ cao 60 phút trước giờ vào phòng thi.",
        "kb_queries": [
            "Mặt bệnh thi",
            "Các mặt bệnh ngoại khoa",
        ],
        "quests": [
            {
                "id": "d6_q1",
                "part": 1,
                "kind": "exam",
                "title": "Ải 1: Speed-Run 15 Cặp Bẫy Dễ Nhầm Toàn 6 Khoa",
                "duration_min": 25,
                "xp": 150,
                "core_20": [
                    "BM1: Sai khớp háng vs Gãy cổ đùi | CEK vs Tắc mạch | Tuyệt đối vs Tương đối.",
                    "BM2: Sỏi OMC vs U đầu tụy | Blumberg vs Phản ứng cơ | Tắc ruột bít vs thắt.",
                    "BM7: CĐQT vs Quặn gan | CTNĐ trước vs sau | Bí đái thường vs BPH | Thận mất chức năng vs Suy thận.",
                    "BM9: Liệt VII TW vs NV | Mắt gấu trúc vs Kính râm | NMC vs DMC trên CLVT | L5 vs S1.",
                    "BM12+5: MSĐĐ (hô hấp đảo chiều + lắc lư trung thất) | Tetani vs Tổn thương quặt ngược | Ngộ độc thuốc tê.",
                ],
                "friction_traps": [
                    "Trả lời nhanh <= 15 giây mỗi cặp — sai cặp nào ghim ngay cặp đó!",
                ],
                "kb_query": "Mặt bệnh thi",
            },
            {
                "id": "d6_q2",
                "part": 2,
                "kind": "boss",
                "title": "FINAL BOSS: Bốc Đề Ngẫu Nhiên 3 Vòng (LT + Khám + Hỏi Phụ)",
                "duration_min": 25,
                "xp": 300,
                "core_20": [
                    "Giả lập đúng phòng thi thật: 1 câu Lý thuyết/Mặt bệnh + 1 thao tác Khám/Thủ thuật + 3 câu hỏi phụ 'Tại sao?'.",
                    "Trình bày gọn, rõ ý, đúng từ khóa ăn điểm của giảng viên.",
                ],
                "friction_traps": [
                    "Không được học thuộc lòng máy móc — mọi triệu chứng phải chốt được 1 câu cơ chế.",
                ],
                "kb_query": "Các mặt bệnh ngoại khoa",
            },
        ],
    },
]


def default_event_progress() -> Dict[str, Any]:
    return {
        "completed_quests": {},
        "xp": 0,
        "streak_days": 0,
        "best_combo": 0,
        "last_active_date": "",
        "weak_traps": [],
        "updated_at": "",
    }


def load_event_progress(storage: HybridStorage) -> Dict[str, Any]:
    raw = storage.get_preference(EVENT_PREF_KEY, "")
    if not raw:
        return default_event_progress()
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return default_event_progress()
    except json.JSONDecodeError:
        return default_event_progress()
    base = default_event_progress()
    base.update(parsed)
    if not isinstance(base.get("completed_quests"), dict):
        base["completed_quests"] = {}
    if not isinstance(base.get("weak_traps"), list):
        base["weak_traps"] = []
    return base


def save_event_progress(storage: HybridStorage, progress: Dict[str, Any]) -> Dict[str, Any]:
    progress["updated_at"] = utc_now_iso()
    storage.set_preference(EVENT_PREF_KEY, json.dumps(progress, ensure_ascii=False))
    return progress


def get_rank_info(xp: int) -> Dict[str, Any]:
    current_idx = 0
    for idx, (threshold, _title, _desc) in enumerate(RANK_TIERS):
        if xp >= threshold:
            current_idx = idx
    cur_min, cur_title, cur_desc = RANK_TIERS[current_idx]
    if current_idx + 1 < len(RANK_TIERS):
        next_min, next_title, _ = RANK_TIERS[current_idx + 1]
        pct = min(1.0, max(0.0, (xp - cur_min) / max(1, next_min - cur_min)))
    else:
        next_min, next_title, pct = cur_min, "MAX RANK", 1.0
    return {
        "title": cur_title,
        "desc": cur_desc,
        "xp": xp,
        "next_xp": next_min,
        "next_title": next_title,
        "progress_pct": pct,
    }


def get_event_stats(progress: Dict[str, Any]) -> Dict[str, Any]:
    completed = progress.get("completed_quests") or {}
    all_quests = [q for d in EVENT_DAYS for q in d["quests"]]
    total_quests = len(all_quests)
    done_quests = sum(1 for q in all_quests if q["id"] in completed)
    total_xp_possible = sum(q["xp"] for q in all_quests)
    unlocked_badges: List[str] = []
    day_status: Dict[int, Dict[str, Any]] = {}
    for d in EVENT_DAYS:
        q_ids = [q["id"] for q in d["quests"]]
        d_done = sum(1 for qid in q_ids if qid in completed)
        boss_q = next((q for q in d["quests"] if q["kind"] == "boss"), None)
        boss_cleared = bool(boss_q and boss_q["id"] in completed)
        if d_done == len(q_ids):
            unlocked_badges.append(d["badge_name"])
        day_status[d["day_index"]] = {
            "done": d_done,
            "total": len(q_ids),
            "boss_cleared": boss_cleared,
            "pct": d_done / max(1, len(q_ids)),
        }
    return {
        "total_quests": total_quests,
        "done_quests": done_quests,
        "completion_pct": done_quests / max(1, total_quests),
        "xp": int(progress.get("xp", 0)),
        "total_xp_possible": total_xp_possible,
        "rank": get_rank_info(int(progress.get("xp", 0))),
        "unlocked_badges": unlocked_badges,
        "day_status": day_status,
        "streak_days": int(progress.get("streak_days", 0)),
        "best_combo": int(progress.get("best_combo", 0)),
    }


def find_day_and_quest(quest_id: str) -> tuple[Dict[str, Any], Dict[str, Any]]:
    for d in EVENT_DAYS:
        for q in d["quests"]:
            if q["id"] == quest_id:
                return d, q
    raise ValueError(f"Không tìm thấy nhiệm vụ `{quest_id}`.")


def complete_quest(
    storage: HybridStorage,
    quest_id: str,
    score: float = 8.0,
    max_combo: int = 3,
    summary: str = "",
    weak_traps: Optional[List[str]] = None,
    today_iso: Optional[str] = None,
) -> Dict[str, Any]:
    day_obj, quest_obj = find_day_and_quest(quest_id)
    progress = load_event_progress(storage)
    completed = progress["completed_quests"]

    already_done = quest_id in completed
    base_xp = int(quest_obj["xp"])
    bonus_xp = 30 if score >= 8.5 else (15 if score >= 7.0 else 0)
    earned_xp = 0 if already_done else (base_xp + bonus_xp)

    today_str = today_iso or date.today().isoformat()
    last_day = str(progress.get("last_active_date") or "")
    if not last_day:
        progress["streak_days"] = 1
    elif last_day != today_str:
        try:
            d_last = datetime.strptime(last_day[:10], "%Y-%m-%d").date()
            d_now = datetime.strptime(today_str[:10], "%Y-%m-%d").date()
            if (d_now - d_last).days == 1:
                progress["streak_days"] = int(progress.get("streak_days", 0)) + 1
            elif (d_now - d_last).days > 1:
                progress["streak_days"] = 1
        except ValueError:
            progress["streak_days"] = max(1, int(progress.get("streak_days", 0)))
    progress["last_active_date"] = today_str
    progress["best_combo"] = max(int(progress.get("best_combo", 0)), int(max_combo))
    progress["xp"] = int(progress.get("xp", 0)) + earned_xp

    completed[quest_id] = {
        "completed_at": utc_now_iso(),
        "score": round(max(0.0, min(10.0, float(score))), 1),
        "max_combo": int(max_combo),
        "xp_earned": base_xp + bonus_xp if not already_done else completed[quest_id].get("xp_earned", base_xp),
        "summary": (summary or f"Đã vượt {quest_obj['title']}").strip(),
    }

    if weak_traps:
        existing = list(progress.get("weak_traps") or [])
        for trap in weak_traps:
            t_clean = str(trap).strip()
            if t_clean and t_clean not in existing:
                existing.append(t_clean)
        progress["weak_traps"] = existing[-25:]

    save_event_progress(storage, progress)
    return {
        "quest_id": quest_id,
        "quest_title": quest_obj["title"],
        "day_label": day_obj["day_label"],
        "already_done": already_done,
        "earned_xp": earned_xp,
        "total_xp": progress["xp"],
        "rank": get_rank_info(progress["xp"]),
        "score": completed[quest_id]["score"],
    }


def reset_quest(storage: HybridStorage, quest_id: str) -> Dict[str, Any]:
    progress = load_event_progress(storage)
    entry = progress["completed_quests"].pop(quest_id, None)
    if entry:
        progress["xp"] = max(0, int(progress.get("xp", 0)) - int(entry.get("xp_earned", 0)))
        save_event_progress(storage, progress)
    return progress


def parse_event_sync_json(raw_paste: str) -> Dict[str, Any]:
    text = (raw_paste or "").strip()
    if not text:
        raise ValueError("Bạn chưa dán khối JSON tổng kết Ải từ Gemini.")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if fenced:
        candidate = fenced.group(1).strip()
    else:
        s = text.find("{")
        e = text.rfind("}")
        candidate = text[s : e + 1] if (s != -1 and e > s) else ""
    if not candidate:
        raise ValueError("Không tìm thấy khối JSON `{...}` trong nội dung bạn vừa dán.")
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON chưa hợp lệ ({exc}). Hãy nhắc Gemini chỉ xuất 1 khối JSON chuẩn.") from exc
    if not isinstance(data, dict):
        raise ValueError("Dữ liệu đồng bộ phải là một object JSON.")
    return data


def ingest_event_sync_result(
    storage: HybridStorage,
    quest_id: str,
    raw_paste: str,
) -> Dict[str, Any]:
    data = parse_event_sync_json(raw_paste)
    score = data.get("score")
    if score is None and isinstance(data.get("scores"), dict):
        vals = [float(v) for v in data["scores"].values() if isinstance(v, (int, float))]
        score = sum(vals) / len(vals) if vals else 8.0
    score_val = float(score) if score is not None else 8.0
    combo_val = int(data.get("max_combo", 3) or 3)
    summary = str(data.get("summary") or data.get("paused_at") or "").strip()
    weak_traps = data.get("weak_traps") or data.get("weak_points") or []
    if not isinstance(weak_traps, list):
        weak_traps = []
    return complete_quest(
        storage=storage,
        quest_id=quest_id,
        score=score_val,
        max_combo=combo_val,
        summary=summary,
        weak_traps=[str(x) for x in weak_traps],
    )


def build_quest_gemini_prompt(
    storage: HybridStorage,
    knowledge: KnowledgeEngine,
    quest_id: str,
    subject_id: str = "ngoai_khoa",
) -> Dict[str, Any]:
    """Build a focused, high-friction, dopamine-driven 1-part Gemini prompt for a single Quest."""
    day_obj, quest_obj = find_day_and_quest(quest_id)
    progress = load_event_progress(storage)
    stats = get_event_stats(progress)
    weak_traps = progress.get("weak_traps") or []

    chunks = knowledge.search(subject_id, quest_obj["kb_query"], top_k=4)
    if chunks:
        parts: List[str] = []
        total_chars = 0
        for ch in chunks:
            block = f"[SOURCE: {ch.file_path} | {ch.heading}]\n{ch.content.strip()}"
            if total_chars + len(block) > 4200 and parts:
                break
            parts.append(block)
            total_chars += len(block)
        kb_excerpt = "\n\n".join(parts)
    else:
        kb_excerpt = "- [SUPPLEMENT]: Ưu tiên bám sát đúng danh mục 20% lõi đề cương Thực hành Ngoại V1 bên dưới và ghi rõ nhãn [SUPPLEMENT] khi mở rộng cơ chế."

    core_bullets = "\n".join(f"  {i + 1}. {item}" for i, item in enumerate(quest_obj["core_20"]))
    trap_bullets = "\n".join(f"  - {t}" for t in quest_obj["friction_traps"])
    weak_line = (
        "\n".join(f"  * {w}" for w in weak_traps[-5:])
        if weak_traps
        else "  * Chưa có bẫy yếu ghi nhận trước đó."
    )

    if quest_obj["kind"] == "exam":
        mode_rules = """CHẾ ĐỘ CHƠI: THỰC CHIẾN THAO TÁC KHÁM & MỐC GIẢI PHẪU (5 ROUND · ~20 PHÚT)
- Không giảng lý thuyết dài dòng! Mỗi lượt chỉ hỏi ĐÚNG 1 tình huống/thao tác khám (bắt tôi mô tả: Tư thế BN -> Thao tác tay/Mốc xương -> Dấu hiệu dương tính -> Ý nghĩa/Cơ chế).
- Nếu tôi trả lời đúng hoặc gần đúng: thưởng ngay `+XP` + tăng `Combo x2/x3`, khen sắc bén 1 dòng rồi đẩy ngay câu hỏi phụ "Tại sao?" để tạo ma sát tối đa cho não.
- Nếu tôi bị kẹt/sai: trừ 1 Tim (HP), KHÔNG giải hết ngay — chỉ tung 1 gợi ý cấp 1 (như manh mối game) bắt tôi tự suy ra; chỉ chốt đáp án gọn <= 5 dòng sau khi tôi thử lại."""
    elif quest_obj["kind"] == "mechanism":
        mode_rules = """CHẾ ĐỘ CHƠI: GIẢI MÃ CƠ CHẾ BỆNH SINH 80/20 (5–6 ROUND · ~25 PHÚT)
- Tuyệt đối KHÔNG chép sách giáo khoa. Chỉ đánh vào đúng 20% kiến thức quyết định 80% điểm thi: Cơ chế bệnh sinh của triệu chứng & Bảng phân biệt dễ sập bẫy.
- Mỗi round dùng cơ chế: [Tình huống lâm sàng 2 dòng] -> Bắt tôi tự suy luận chuỗi nhân-quả (A -> B -> C -> Triệu chứng) -> Bạn chấm điểm theo thang HP/Combo + vẽ sơ đồ mũi tên ASCII/Mermaid cực ngắn để khắc sâu vào não.
- Luôn hỏi ngược 1 câu "Tại sao lại vậy?" hoặc "Nếu đổi chi tiết X thì chẩn đoán đổi thành gì?"."""
    else:
        mode_rules = f"""CHẾ ĐỘ CHƠI: ĐẤU BOSS VẤN ĐÁP PHÒNG THI ({day_obj['boss_name']})
- Boss có **100 HP**, tôi có **3 Tim**.
- Nhập vai Giảng viên chấm thi Thực hành Ngoại Vòng 1 (nghiêm nhưng cực cuốn):
  * Vòng 1 (30 HP): Bốc 1 câu Lý thuyết/Mặt bệnh trọng tâm — bắt tôi trình bày theo khung 4 dòng (Cơ chế -> 3-5 triệu chứng quyết định -> CLS vàng -> Biến chứng/Phân biệt).
  * Vòng 2 (30 HP): Bốc 1 thao tác Khám/Thủ thuật — bắt tôi mô tả chuẩn mốc giải phẫu & thao tác.
  * Vòng 3 (40 HP): Bắn liên thanh 3 câu hỏi phụ xoáy bẫy cơ chế "Tại sao?" (mỗi câu trả lời đúng gây sát thương chí mạng vào Boss).
- Sau mỗi lượt trả lời, hiển thị thanh trạng thái ngắn gọn: `BOSS HP: [███░░░] XX/100 | TIM: ♥♥♥ | COMBO: xN` để kích thích dopamine."""

    prompt = f"""Bạn là **GAME MASTER & GIA SƯ NGOẠI KHOA 80/20** điều khiển sự kiện giới hạn:
**CHIẾN DỊCH THỰC HÀNH NGOẠI VÒNG 1 (25/12 – 30/12/2026)**

=== THÔNG TIN NHIỆM VỤ HIỆN TẠI ===
- Ngày / Khoa: {day_obj['day_label']} · {day_obj['dept_name']}
- Nhiệm vụ (Phần {quest_obj['part']}/{len(day_obj['quests'])} của buổi học): **{quest_obj['title']}**
- Thời lượng mục tiêu: ~{quest_obj['duration_min']} phút | Phần thưởng: **+{quest_obj['xp']} XP**
- Trạng thái người chơi: **{stats['rank']['title']}** ({stats['xp']} XP · Chuỗi {stats['streak_days']} ngày)

=== LUẬT CHƠI TẠO MA SÁT NÃO TỐI ĐA & KÍCH THÍCH DOPAMINE ===
{mode_rules}
- Giữ mỗi tin nhắn ngắn, sắc, dễ đọc trên cả điện thoại và máy tính; mỗi lượt CHỈ hỏi 1 câu duy nhất rồi DỪNG chờ tôi trả lời.
- Mọi kiến thức ngoài tài liệu nguồn gắn nhãn `[SUPPLEMENT]`. {SAFETY_DISCLAIMER}

=== 20% KIẾN THỨC LÕI PHẢI QUÉT SẠCH TRONG PHẦN NÀY ===
{core_bullets}

=== BẪY CÂU HỎI PHỤ BẮT BUỘC PHẢI GÀI VÀO TRẬN ĐẤU ===
{trap_bullets}

=== ĐIỂM YẾU TỪ CÁC ẢI TRƯỚC (NẾU LIÊN QUAN THÌ KIỂM TRA LẠI) ===
{weak_line}

=== TÀI LIỆU NGUỒN [SOURCE] TỪ KHO D:\ngoại ===
{kb_excerpt}

=== GIAO THỨC KẾT THÚC ẢI ĐỂ CỘNG XP VỀ APP ({EVENT_SYNC_SCHEMA}) ===
Khi tôi vượt ải xong HOẶC khi tôi nhắn đúng câu `HOÀN THÀNH ẢI`, hãy ngừng hỏi và trả về DUY NHẤT 1 khối ```json hợp lệ đúng mẫu sau để tôi dán về App nhận XP và mở khóa huy hiệu:
```json
{{
  "schema": "{EVENT_SYNC_SCHEMA}",
  "quest_id": "{quest_obj['id']}",
  "score": 8.5,
  "max_combo": 4,
  "weak_traps": ["Ghi ngắn 1-2 bẫy tôi còn ngập ngừng (để rỗng [] nếu chắc hết)"],
  "summary": "Tóm tắt 1 câu kết quả trận đấu và điểm sáng nhất"
}}
```
Bây giờ hãy mở màn thật cuốn trong <= 4 dòng (hiển thị tên Ải, thanh HP/Tim/Combo) và tung ngay **ROUND 1** để não tôi bắt đầu ma sát!"""

    return {
        "prompt": prompt,
        "day": day_obj,
        "quest": quest_obj,
        "chunks_count": len(chunks),
        "char_count": len(prompt),
    }
