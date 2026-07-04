"""
generate_report.py — Tạo báo cáo nghiên cứu khoa học (.docx)
==============================================================
5 thành viên: Lê Anh Quân Trường, Ngô Tùng Anh Tú,
              Nguyễn Trương Anh Tú, Trần Ngọc Trung, Trần Minh Đức
Lớp: Trí Tuệ Nhân Tạo
"""

import os
import sys
import json

sys.stdout.reconfigure(encoding="utf-8")

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
PLOT_DIR = os.path.join(BASE_DIR, "plots")
OUTPUT_FILE = os.path.join(BASE_DIR, "Bao_cao_nghien_cuu.docx")

AUTHORS = [
    "Lê Anh Quân Trường",
    "Ngô Tùng Anh Tú",
    "Nguyễn Trương Anh Tú",
    "Trần Ngọc Trung",
    "Trần Minh Đức",
]
CLASS_NAME = "Trí Tuệ Nhân Tạo"

DATASET_KEYS = ["diabetes", "heart", "chronic"]
DATASET_NAMES = {
    "diabetes": "Bệnh Tiểu Đường (Diabetes Disease)",
    "heart": "Bệnh Tim Mạch (Heart Disease)",
    "chronic": "Bệnh Thận Mạn Tính (Chronic Kidney Disease)",
}
DATASET_SOURCES = {
    "diabetes": "Kaggle — mathchi/diabetes-data-set (PIMA Indian Diabetes)",
    "heart": "Kaggle — johnsmith88/heart-disease-dataset",
    "chronic": "Kaggle — mansoordaku/ckdisease (UCI Chronic Kidney Disease)",
}
MODEL_NAMES = ["SVM", "KNN", "Decision Tree", "Random Forest", "XGBoost"]


def load_summary(ds_key):
    with open(os.path.join(RESULT_DIR, ds_key, "summary.json"), encoding="utf-8") as f:
        return json.load(f)


def set_cell_shading(cell, color):
    shading = cell._element.get_or_add_tcPr()
    shading_elm = shading.makeelement(qn("w:shd"), {
        qn("w:val"): "clear", qn("w:color"): "auto", qn("w:fill"): color
    })
    shading.append(shading_elm)


def add_heading_custom(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x0F, 0x41, 0x6D)
    return h


def add_table_from_data(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(10)
        set_cell_shading(cell, "2E75B6")
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row_data in enumerate(rows, 1):
        for c_idx, val in enumerate(row_data):
            cell = table.rows[r_idx].cells[c_idx]
            cell.text = str(val)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(9)

    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = Inches(w)

    return table


def generate():
    doc = Document()

    for section in doc.sections:
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)

    # ── TRANG TIÊU ĐỀ ──
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("BÁO CÁO NGHIÊN CỨU KHOA HỌC")
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = RGBColor(0x0F, 0x41, 0x6D)

    doc.add_paragraph()

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run(
        "So sánh 5 thuật toán Machine Learning trên 3 bộ dữ liệu y tế\n"
        "với xử lý mất cân bằng dữ liệu bằng SMOTE"
    )
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(0x3B, 0x5B, 0x8C)

    doc.add_paragraph()
    doc.add_paragraph()

    authors_p = doc.add_paragraph()
    authors_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = authors_p.add_run("Nghiên cứu được thực hiện bởi:")
    run.font.size = Pt(12)
    run.italic = True

    doc.add_paragraph()

    for i, author in enumerate(AUTHORS, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(f"{i}. {author}")
        run.font.size = Pt(13)
        run.bold = True

    doc.add_paragraph()

    class_p = doc.add_paragraph()
    class_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = class_p.add_run(f"Lớp: {CLASS_NAME}")
    run.font.size = Pt(13)
    run.bold = True
    run.font.color.rgb = RGBColor(0x3B, 0x5B, 0x8C)

    doc.add_paragraph()
    doc.add_paragraph()

    date_p = doc.add_paragraph()
    date_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = date_p.add_run("Năm 2026")
    run.font.size = Pt(12)

    doc.add_page_break()

    # ── TÓM TẮT (ABSTRACT) ──
    add_heading_custom(doc, "TÓM TẮT", level=1)

    summaries = {k: load_summary(k) for k in DATASET_KEYS}

    abstract_text = (
        "Báo cáo này trình bày kết quả nghiên cứu so sánh 5 thuật toán Machine Learning "
        "bao gồm Support Vector Machine (SVM), K-Nearest Neighbors (KNN), Decision Tree, "
        "Random Forest và XGBoost trên 3 bộ dữ liệu y tế: Bệnh Tiểu Đường (PIMA Indian), "
        "Bệnh Tim Mạch và Bệnh Thận Mạn Tính. Các bộ dữ liệu đều được lấy từ Kaggle. "
        "Nghiên cứu đặc biệt xem xét vấn đề mất cân bằng dữ liệu — một thách thức thường gặp "
        "trong các bộ dữ liệu y tế — và áp dụng kỹ thuật SMOTE (Synthetic Minority "
        "Over-sampling Technique) để xử lý. Đánh giá mô hình được thực hiện bằng 5-Fold "
        "Stratified Cross-Validation với các metric: Accuracy, Precision, Recall, F1-Score, "
        "ROC-AUC và Confusion Matrix. Kết quả cho thấy XGBoost và Random Forest đạt hiệu "
        "suất cao nhất trên tất cả 3 bộ dữ liệu, với F1-Score đạt 0.65–1.00. SMOTE đóng góp "
        "tích cực vào việc cải thiện Recall của lớp thiểu số, giảm chênh lệch giữa Precision "
        "và Recall."
    )
    p = doc.add_paragraph(abstract_text)
    p.paragraph_format.line_spacing = 1.5
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for run in p.runs:
        run.font.size = Pt(11)

    keywords_p = doc.add_paragraph()
    run = keywords_p.add_run("Từ khóa: ")
    run.bold = True
    run.font.size = Pt(11)
    run = keywords_p.add_run(
        "Machine Learning, SMOTE, mất cân bằng dữ liệu, Bệnh Tiểu Đường, Bệnh Tim Mạch, "
        "Bệnh Thận Mạn Tính, SVM, KNN, Decision Tree, Random Forest, XGBoost."
    )
    run.font.size = Pt(11)
    run.italic = True

    doc.add_page_break()

    # ── 1. GIỚI THIỆU ──
    add_heading_custom(doc, "1. GIỚI THIỆU", level=1)

    intro_paragraphs = [
        "Trong thời đại số hóa của ngành y tế, việc ứng dụng Machine Learning (ML) vào chẩn đoán "
        "và dự đoán bệnh đã trở thành một hướng nghiên cứu điển hình. Các thuật toán ML có thể phát "
        "hiện các mô hình phức tạp trong dữ liệu y mà con người khó nhìn ra, từ đó hỗ trợ bác sĩ "
        "ra quyết định chẩn đoán sớm và chính xác hơn.",

        "Tuy nhiên, một thách thức lớn trong dữ liệu y tế là mất cân bằng dữ liệu (imbalanced data). "
        "Khi một lớp chiếm tỷ lệ áp đảo (ví dụ: 90% khỏe, 10% bệnh), các mô hình ML có xu hướng "
        "chệnh về lớp đa số, dẫn đến Accuracy ảo cao nhưng Recall của lớp thiểu số rất thấp. "
        "Điều này đặc biệt nguy hiểm trong y tế, vì bỏ sót bệnh (False Negative) có thể có "
        "hậu quả nghiêm trọng.",

        "Nghiên cứu này so sánh 5 thuật toán ML phổ biến (SVM, KNN, Decision Tree, Random Forest, "
        "XGBoost) trên 3 bộ dữ liệu y tế khác nhau để đánh giá hiệu quả của chúng trong cả tình huống "
        "cân bằng và mất cân bằng. Kỹ thuật SMOTE được áp dụng để xử lý mất cân bằng, được tích hợp "
        "trong imblearn.Pipeline để chống data leakage trong quá trình Cross-Validation.",

        "Các đóng góp chính của nghiên cứu này gồm: (1) So sánh tổng quát 5 thuật toán ML trên 3 "
        "bộ dữ liệu y tế; (2) Phân tích tác động của SMOTE đến hiệu suất của từng thuật toán; "
        "(3) Cung cấp một hệ thống web dashboard trực quan hóa kết quả; (4) Đề xuất khuyến nghị "
        "chọn thuật toán và kỹ thuật xử lý mất cân bằng theo từng loại bệnh.",
    ]

    for para_text in intro_paragraphs:
        p = doc.add_paragraph(para_text)
        p.paragraph_format.line_spacing = 1.5
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for run in p.runs:
            run.font.size = Pt(11)

    doc.add_page_break()

    # ── 2. PHƯƠNG PHÁP NGHIÊN CỨU ──
    add_heading_custom(doc, "2. PHƯƠNG PHÁP NGHIÊN CỨU", level=1)

    # 2.1 Datasets
    add_heading_custom(doc, "2.1. Mô tả bộ dữ liệu", level=2)

    p = doc.add_paragraph(
        "Nghiên cứu sử dụng 3 bộ dữ liệu y tế lấy từ Kaggle, bao gồm các bệnh phổ biến "
        "và có ý nghĩa lâm sàng trong Machine Learning:"
    )
    p.paragraph_format.line_spacing = 1.5
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for run in p.runs:
        run.font.size = Pt(11)

    ds_rows = []
    for k in DATASET_KEYS:
        s = summaries[k]
        ds_rows.append([
            DATASET_NAMES[k],
            str(s["dataset"]["n_total"]),
            str(s["dataset"]["n_features"]),
            f'{s["dataset"]["n_healthy"]} / {s["dataset"]["n_disease"]}',
            f'{s["dataset"]["ratio"]}',
            "Có" if s["dataset"]["is_imbalanced"] else "Không",
        ])

    add_table_from_data(
        doc,
        ["Bộ dữ liệu", "Số mẫu", "Số đặc trưng", "Khỏe/Bệnh", "Tỷ lệ", "Mất cân bằng"],
        ds_rows,
    )

    doc.add_paragraph()

    for k in DATASET_KEYS:
        s = summaries[k]
        add_heading_custom(doc, f"  — {DATASET_NAMES[k]}", level=3)

        p = doc.add_paragraph(
            f"Nguồn: {DATASET_SOURCES[k]}\n"
            f"Tổng số mẫu: {s['dataset']['n_total']} | Số đặc trưng: {s['dataset']['n_features']}\n"
            f"Phân bố lớp: Khỏe = {s['dataset']['n_healthy']} ({s['dataset']['n_healthy']/s['dataset']['n_total']*100:.1f}%), "
            f"Bệnh = {s['dataset']['n_disease']} ({s['dataset']['n_disease']/s['dataset']['n_total']*100:.1f}%)\n"
            f"Tỷ lệ cân bằng (min/max): {s['dataset']['ratio']}"
        )
        p.paragraph_format.line_spacing = 1.5
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for run in p.runs:
            run.font.size = Pt(11)

    doc.add_page_break()

    # 2.2 Preprocessing
    add_heading_custom(doc, "2.2. Xử lý dữ liệu trước khi huấn luyện", level=2)

    preprocessing_text = [
        "Các bước tiền xử lý được áp dụng đồng nhất cho tất cả 3 bộ dữ liệu:",

        "(1) Loại bỏ giá trị thiếu (Missing Values): Tính toán số lượng giá trị NaN trong từng cột, "
        "sau đó loại bỏ các dòng có giá trị thiếu (dropna). Bộ dữ liệu Chronic Kidney Disease có nhiều "
        "cột với giá trị thiếu nhất và các giá trị có chứa khoảng trắng dư thừa.",

        "(2) Mã hóa biến phân loại (Categorical Encoding): Sử dụng LabelEncoder để chuyển các biến "
        "phân loại (ví dụ: normal/abnormal, yes/no) thành giá trị số (0, 1). Điều này áp dụng cho "
        "bộ dữ liệu Chronic Kidney Disease với 10 biến phân loại.",

        "(3) Chuẩn hóa đặc trưng (Feature Scaling): Sử dụng StandardScaler để chuẩn hóa tất cả "
        "biến về phân phối có trung bình 0 và độ lệch chuẩn 1. Bước này đặt trong pipeline để "
        "đảm bảo không xảy ra data leakage.",
    ]

    for para_text in preprocessing_text:
        p = doc.add_paragraph(para_text)
        p.paragraph_format.line_spacing = 1.5
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for run in p.runs:
            run.font.size = Pt(11)

    # 2.3 SMOTE
    add_heading_custom(doc, "2.3. Xử lý mất cân bằng dữ liệu bằng SMOTE", level=2)

    smote_text = [
        "SMOTE (Synthetic Minority Over-sampling Technique) là kỹ thuật tăng mẫu tổng hợp cho lớp "
        "thiểu số. Thay vì chỉ đơn nhân bản mẫu có sẵn (Random Oversampling), SMOTE tạo ra mẫu mới "
        "bằng cách nội suy giữa các mẫu lớp thiểu số với hàng xóm gần nhất (k=5).",

        "Các bước chính của SMOTE:",

        "Bước 1: Xác định lớp thiểu số (minority class).",
        "Bước 2: Với mỗi mẫu trong lớp thiểu số, tìm k hàng xóm gần nhất (k=5).",
        "Bước 3: Chọn ngẫu nhiên một hàng xóm, tạo mẫu mới tại điểm trung gian giữa mẫu gốc "
        "và hàng xóm đó bằng nội suy tuyến tính.",
        "Bước 4: Lặp lại cho đến khi số mẫu lớp thiểu số bằng lớp đa số.",

        "Điều quan trọng trong nghiên cứu này là SMOTE được tích hợp trong imblearn.Pipeline "
        "thay vì sklearn.Pipeline, để SMOTE chỉ chạy trong fold train của Cross-Validation mà "
        "không ảnh hưởng đến fold test. Nếu áp dụng SMOTE cho toàn bộ dataset trước khi chia "
        "train/test, các mẫu tổng hợp có thể rò rỉ sang tập test (data leakage), dẫn đến "
        "metrics ảo cao.",

        "Pipeline đúng: SMOTE → StandardScaler → Classifier (mỗi bước chỉ fit trong fold train).",
    ]

    for para_text in smote_text:
        p = doc.add_paragraph(para_text)
        p.paragraph_format.line_spacing = 1.5
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for run in p.runs:
            run.font.size = Pt(11)

    # 2.4 Models
    add_heading_custom(doc, "2.4. Các thuật toán Machine Learning", level=2)

    p = doc.add_paragraph(
        "Nghiên cứu này so sánh 5 thuật toán Machine Learning phổ biến, mỗi thuật toán "
        "được tích hợp trong cùng một pipeline (SMOTE + StandardScaler + Classifier):"
    )
    p.paragraph_format.line_spacing = 1.5
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for run in p.runs:
        run.font.size = Pt(11)

    model_desc = [
        ("Support Vector Machine (SVM)",
         "SVM với RBF kernel, C=1.0. SVM tìm siêu phẳng phân chia tối ưu giữa các lớp, "
         "RBF kernel cho phép phân chia phi tuyến tính."),
        ("K-Nearest Neighbors (KNN)",
         "KNN với k=7, đánh dấu mẫu test dựa trên k hàng xóm gần nhất. KNN không cần huấn luyện "
         "tuy nhiên nhạy cảm với quy mô đặc trưng."),
        ("Decision Tree",
         "Decision Tree với max_depth=10. Mô hình phân chia dữ liệu thành các nhánh dựa trên "
         "ngưỡng của đặc trưng. Dễ bị overfitting nên giới hạn độ sâu cây."),
        ("Random Forest",
         "Random Forest với 300 cây (n_estimators=300). Ensemble của nhiều Decision Tree, giảm "
         "variance và overfitting, là một trong các thuật toán mạnh nhất cho classification."),
        ("XGBoost",
         "XGBoost với 300 estimators, max_depth=5, learning_rate=0.1. Gradient Boosting qua "
         "các lần lặp, hiệu quả cao cho các bảng dữ liệu có cấu trúc phức tạp."),
    ]

    for name, desc in model_desc:
        p = doc.add_paragraph()
        run = p.add_run(f"  • {name}: ")
        run.bold = True
        run.font.size = Pt(11)
        run = p.add_run(desc)
        run.font.size = Pt(11)
        p.paragraph_format.line_spacing = 1.5
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # 2.5 Evaluation
    add_heading_custom(doc, "2.5. Các metric đánh giá", level=2)

    p = doc.add_paragraph(
        "Để đánh giá hiệu suất của 5 mô hình, nghiên cứu sử dụng các metric sau:"
    )
    p.paragraph_format.line_spacing = 1.5
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for run in p.runs:
        run.font.size = Pt(11)

    metrics_desc = [
        ("Accuracy", "Tỷ lệ dự đoán đúng / tổng số mẫu. Đơn giản nhưng dễ bị lừa trong dữ liệu mất cân bằng."),
        ("Precision", "Tỷ lệ dự đoán đúng bệnh trong tổng số dự đoán bệnh. Precision cao = giảm sai dương (False Positive)."),
        ("Recall", "Tỷ lệ dự đoán đúng bệnh trong tổng số bệnh thật. Recall cao = giảm bỏ sót (False Negative)."),
        ("F1-Score", "Trung bình điều hòa (harmonic mean) của Precision và Recall. Cân bằng giữa hai metric."),
        ("ROC-AUC", "Diện tích dưới đường cong ROC. Thước đo khả năng phân biệt 2 lớp, giá trị 0.5–1.0."),
        ("Confusion Matrix", "Bảng thể hiện chi tiết TP, TN, FP, FN cho mỗi mô hình."),
    ]

    for name, desc in metrics_desc:
        p = doc.add_paragraph()
        run = p.add_run(f"  • {name}: ")
        run.bold = True
        run.font.size = Pt(11)
        run = p.add_run(desc)
        run.font.size = Pt(11)
        p.paragraph_format.line_spacing = 1.5
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    doc.add_page_break()

    # ── 3. KẾT QUẢ ──
    add_heading_custom(doc, "3. KẾT QUẢ NGHIÊN CỨU", level=1)

    p = doc.add_paragraph(
        "Kết quả đánh giá được thực hiện bằng 5-Fold Stratified Cross-Validation và kiểm "
        "tra trên tập Test (80/20 split). Sau đây là kết quả chi tiết cho từng bộ dữ liệu:"
    )
    p.paragraph_format.line_spacing = 1.5
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for run in p.runs:
        run.font.size = Pt(11)

    for ds_idx, k in enumerate(DATASET_KEYS):
        s = summaries[k]
        add_heading_custom(doc, f"3.{ds_idx+1}. {DATASET_NAMES[k]}", level=2)

        p = doc.add_paragraph(
            f"Tổng quan: {s['dataset']['n_total']} mẫu, {s['dataset']['n_features']} đặc trưng. "
            f"Phân bố: Khỏe = {s['dataset']['n_healthy']}, Bệnh = {s['dataset']['n_disease']}. "
            f"Tỷ lệ cân bằng: {s['dataset']['ratio']} "
            f"({'MẤT CÂN BẰNG' if s['dataset']['is_imbalanced'] else 'Khá cân bằng'})."
        )
        p.paragraph_format.line_spacing = 1.5
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for run in p.runs:
            run.font.size = Pt(11)

        # CV Results table
        p = doc.add_paragraph()
        run = p.add_run(f"Bảng {ds_idx*2+1}. Kết quả 5-Fold Cross-Validation (mean)")
        run.bold = True
        run.font.size = Pt(10)

        cv_headers = ["Mô hình", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
        cv_rows = []
        for row in sorted(s["cv_results"], key=lambda x: x["f1 (mean)"], reverse=True):
            cv_rows.append([
                row["Model"],
                f'{row["accuracy (mean)"]:.4f}',
                f'{row["precision (mean)"]:.4f}',
                f'{row["recall (mean)"]:.4f}',
                f'{row["f1 (mean)"]:.4f}',
                f'{row["roc_auc (mean)"]:.4f}',
            ])
        add_table_from_data(doc, cv_headers, cv_rows)

        doc.add_paragraph()

        # Test metrics table
        p = doc.add_paragraph()
        run = p.add_run(f"Bảng {ds_idx*2+2}. Evaluation Metrics trên Test Set (80/20 split)")
        run.bold = True
        run.font.size = Pt(10)

        test_headers = ["Mô hình", "Accuracy", "Precision", "Recall", "F1-Score"]
        test_rows = []
        sorted_test = sorted(s["test_metrics"].items(), key=lambda x: x[1]["f1"], reverse=True)
        for name, m in sorted_test:
            test_rows.append([
                name,
                f'{m["accuracy"]:.4f}',
                f'{m["precision"]:.4f}',
                f'{m["recall"]:.4f}',
                f'{m["f1"]:.4f}',
            ])
        add_table_from_data(doc, test_headers, test_rows)

        doc.add_paragraph()

        # Confusion Matrix (Best model)
        best_name = sorted_test[0][0]
        best_cm = s["confusion_matrices"][best_name]
        p = doc.add_paragraph()
        run = p.add_run(
            f"Confusion Matrix của mô hình tốt nhất ({best_name}): "
            f"TN={best_cm[0][0]}, FP={best_cm[0][1]}, FN={best_cm[1][0]}, TP={best_cm[1][1]}"
        )
        run.font.size = Pt(10)
        run.italic = True

        # Top features correlation
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.5
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(
            f"\nTop 3 đặc trưng có tương quan cao nhất với target: "
        )
        run.bold = True
        run.font.size = Pt(11)

        sorted_corr = sorted(s["feature_target_correlation"].items(), key=lambda x: abs(x[1]), reverse=True)
        top3 = sorted_corr[:3]
        corr_str = ", ".join([f"{f} (r={v:.3f})" for f, v in top3])
        run = p.add_run(corr_str + ".")
        run.font.size = Pt(11)

        # Images
        doc.add_paragraph()
        plot_dir = os.path.join(PLOT_DIR, k)

        dist_path = os.path.join(plot_dir, "01_distribution_corr.png")
        if os.path.exists(dist_path):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(f"Hình {ds_idx*3+1}. {DATASET_NAMES[k]} — Phân bố nhãn và Correlation Heatmap")
            run.bold = True
            run.font.size = Pt(9)
            doc.add_picture(dist_path, width=Inches(6.0))

        cm_path = os.path.join(plot_dir, "03_confusion_matrices.png")
        if os.path.exists(cm_path):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(f"Hình {ds_idx*3+2}. {DATASET_NAMES[k]} — Confusion Matrices của 5 mô hình")
            run.bold = True
            run.font.size = Pt(9)
            doc.add_picture(cm_path, width=Inches(6.0))

        roc_path = os.path.join(plot_dir, "04_roc_curves.png")
        if os.path.exists(roc_path):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(f"Hình {ds_idx*3+3}. {DATASET_NAMES[k]} — ROC Curves của 5 mô hình")
            run.bold = True
            run.font.size = Pt(9)
            doc.add_picture(roc_path, width=Inches(5.5))

        doc.add_page_break()

    # ── 4. BÀN LUẬN ──
    add_heading_custom(doc, "4. BÀN LUẬN", level=1)

    discussion_paragraphs = [
        "Từ kết quả nghiên cứu, có thể rút ra một nhận xét tổng quát: XGBoost và Random Forest "
        "là hai thuật toán có hiệu suất tốt nhất trên tất cả 3 bộ dữ liệu. Cả hai đều là ensemble "
        "methods — kết hợp nhiều mô hình để giảm overfitting và tăng độ chính xác.",

        "Trên bộ dữ liệu Bệnh Tiểu Đường (tỷ lệ cân bằng 0.536, mất cân bằng), Random Forest "
        "đạt Accuracy 75.26% và F1-Score 65.76% trong Cross-Validation. Hiệu suất này không quá "
        "cao do đặc trưng của PIMA dataset gồm nhiều giá trị 0 không hợp lý (ví dụ: BloodPressure=0) "
        "và phân bố lớp lệch 65/35. Tuy nhiên, SMOTE giúp Recall của lớp bệnh (1) được cải thiện "
        "so với không xử lý.",

        "Trên bộ dữ liệu Bệnh Tim Mạch (tỷ lệ cân bằng 0.949, gần cân bằng), XGBoost đạt Accuracy "
        "100% và F1-Score 100% trong CV, Random Forest cũng đạt 99.61%. Hiệu suất cao này một phần "
        "do dataset này có 1025 mẫu (lớn nhất trong 3 bộ) và tỷ lệ cân bằng gần 1:1. Tuy nhiên, "
        "Accuracy 100% có thể cho thấy dấu hiệu overfitting, cần kiểm tra thêm với dữ liệu mới.",

        "Trên bộ dữ liệu Bệnh Thận Mạn Tính (tỷ lệ cân bằng 0.637, mất cân bằng), Random Forest "
        "đạt Accuracy 100% và F1-Score 100%. Bộ dữ liệu này có nhiều đặc trưng (24 features) và "
        "các chỉ số sinh hóa có mối liên hệ mạnh với trạng thái thận, giúp mô hình phân biệt "
        "tuyệt đối giữa CKD và không CKD.",

        "Vai trò của SMOTE trong nghiên cứu này đặc biệt đánh giá về mặt Recall. Khi dữ liệu "
        "mất cân bằng, mô hình có xu hướng giảm Recall của lớp thiểu số để tăng Accuracy tổng. "
        "SMOTE giúp cân bằng lại bằng cách tăng số mẫu lớp thiểu số, nhờ đó Recall được cải thiện "
        "đặc biệt với SVM và KNN — hai thuật toán nhạy cảm với tỷ lệ lớp.",

        "Decision Tree là thuật toán có hiệu suất thấp nhất trong 5 mô hình. Điều này phù hợp với "
        "lý thuyết về Decision Tree: một cây đơn lẻ dễ bị overfitting, và độ sâu tối đa (max_depth=10) "
        "vẫn chưa đủ để phân chia phức tạp trong các bộ dữ liệu này.",

        "Việc tích hợp SMOTE trong imblearn.Pipeline thay vì áp dụng trước khi chia train/test là "
        "một bước then chốt trong nghiên cứu. Thủ tục này chống data leakage, đảm bảo các metrics "
        "đánh giá là thực tế, không ảo cao khi có mẫu tổng hợp xuất hiện trong tập test.",
    ]

    for para_text in discussion_paragraphs:
        p = doc.add_paragraph(para_text)
        p.paragraph_format.line_spacing = 1.5
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for run in p.runs:
            run.font.size = Pt(11)

    doc.add_page_break()

    # ── 5. KẾT LUẬN ──
    add_heading_custom(doc, "5. KẾT LUẬN", level=1)

    conclusion_paragraphs = [
        "Nghiên cứu đã so sánh 5 thuật toán Machine Learning (SVM, KNN, Decision Tree, "
        "Random Forest, XGBoost) trên 3 bộ dữ liệu y tế (Bệnh Tiểu Đường, Bệnh Tim Mạch, "
        "Bệnh Thận Mạn Tính) với áp dụng SMOTE để xử lý mất cân bằng.",

        "Kết quả cho thấy Random Forest và XGBoost là hai thuật toán hiệu quả nhất, đạt "
        "F1-Score 0.65–1.00 trên cả 3 bộ dữ liệu. SMOTE đóng vai trò quan trọng trong việc "
        "cải thiện Recall của lớp thiểu số, đặc biệt khi bộ dữ liệu có mất cân bằng (ratio < 0.8).",

        "Hướng phát triển tiếp theo có thể mở rộng nghiên cứu bằng cách: (1) Sử dụng thêm "
        "các phương pháp xử lý mất cân bằng khác (ADASYN, Tomek Links, class weight) để so "
        "sánh; (2) Thực hiện hyperparameter tuning cho các mô hình tốt nhất; (3) Thử thêm "
        "bộ dữ liệu y tế khác (ví dụ: Cancer, Stroke) để đánh giá tính tổng quát; (4) Phát triển "
        "mô hình ensemble gộp 5 thuật toán để tăng hiệu suất thêm.",
    ]

    for para_text in conclusion_paragraphs:
        p = doc.add_paragraph(para_text)
        p.paragraph_format.line_spacing = 1.5
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for run in p.runs:
            run.font.size = Pt(11)

    doc.add_page_break()

    # ── 6. TÀI LIỆU THAM KHẢO ──
    add_heading_custom(doc, "6. TÀI LIỆU THAM KHẢO", level=1)

    references = [
        "[1] Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: "
        "Synthetic Minority Over-sampling Technique. Journal of Artificial Intelligence Research, 16, 321–357.",

        "[2] Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., & Johannes, R. S. (1988). "
        "Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. "
        "Proceedings of the Annual Symposium on Computer Application in Medical Care, 261–265.",

        "[3] Detrano, R., et al. (1989). International application of a new probability score "
        "for coronary artery disease. American College of Cardiology, 14(3), 689–697.",

        "[4] Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. "
        "Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery "
        "and Data Mining, 785–794.",

        "[5] Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",

        "[6] Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273–297.",

        "[7] Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. "
        "IEEE Transactions on Information Theory, 13(1), 21–27.",

        "[8] Quinlan, J. R. (1986). Induction of decision trees. Machine Learning, 1(1), 81–106.",

        "[9] Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python "
        "Toolbox to Tackle the Curse of Imbalanced Datasets in Machine Learning. "
        "Journal of Machine Learning Research, 18(17), 1–5.",

        "[10] Kaggle. (2023). Diabetes Data Set, Heart Disease Dataset, Chronic Kidney Disease Dataset. "
        "Truy cập từ https://www.kaggle.com",
    ]

    for ref in references:
        p = doc.add_paragraph(ref)
        p.paragraph_format.line_spacing = 1.5
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(-1)
        p.paragraph_format.left_indent = Cm(1)
        for run in p.runs:
            run.font.size = Pt(10)

    # ── PHỤ LỤC: THÀNH VIÊN ──
    doc.add_page_break()
    add_heading_custom(doc, "PHỤ LỤC: DANH SÁCH THÀNH VIÊN NHÓM", level=1)

    author_rows = []
    for i, author in enumerate(AUTHORS, 1):
        author_rows.append([str(i), author])
    add_table_from_data(doc, ["STT", "Họ và Tên"], author_rows, col_widths=[0.5, 4.0])

    doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"Lớp: {CLASS_NAME}")
    run.bold = True
    run.font.size = Pt(13)
    run.font.color.rgb = RGBColor(0x0F, 0x41, 0x6D)

    # Save
    doc.save(OUTPUT_FILE)
    print(f"Đã tạo báo cáo: {OUTPUT_FILE}")
    print(f"Kích thước: {os.path.getsize(OUTPUT_FILE) / 1024:.1f} KB")


if __name__ == "__main__":
    generate()