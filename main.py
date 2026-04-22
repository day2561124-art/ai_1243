from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from sklearn.datasets import load_iris

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILES = {
    "KNN": "knn.joblib",
    "羅吉斯迴歸": "logisticregression.joblib",
    "高斯貝葉斯": "gaussiannb.joblib",
    "XGBoost": "xgboost.joblib",
}
SCALER_PRIORITY = ("scaler_iris.joblib", "scaler.joblib")
SPECIES_LABELS = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica",
}
FEATURE_TEXT = [
    ("花萼長度", "Sepal Length"),
    ("花萼寬度", "Sepal Width"),
    ("花瓣長度", "Petal Length"),
    ("花瓣寬度", "Petal Width"),
]


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(15, 157, 88, 0.18), transparent 34%),
                    radial-gradient(circle at top right, rgba(66, 133, 244, 0.16), transparent 28%),
                    linear-gradient(180deg, #f6fbf7 0%, #eef6ff 100%);
            }
            .block-container {
                max-width: 1120px;
                padding-top: 2.2rem;
                padding-bottom: 2rem;
            }
            .hero-card,
            .result-card,
            .info-card {
                background: rgba(255, 255, 255, 0.96);
                border: 1px solid rgba(22, 59, 84, 0.12);
                border-radius: 24px;
                box-shadow: 0 18px 42px rgba(18, 52, 86, 0.12);
                padding: 1.4rem 1.5rem;
                backdrop-filter: blur(12px);
            }
            .hero-card {
                padding: 1.8rem 2rem;
                margin-bottom: 1.2rem;
            }
            .eyebrow {
                color: #2d6a4f;
                font-size: 0.9rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                margin-bottom: 0.4rem;
            }
            .hero-card h1,
            .result-card h2 {
                color: #12324e;
                margin: 0;
            }
            h1,
            h2,
            h3 {
                color: #12324e;
            }
            div[data-testid="stHeading"] h1,
            div[data-testid="stHeading"] h2,
            div[data-testid="stHeading"] h3,
            div[data-testid="stMarkdownContainer"] h1,
            div[data-testid="stMarkdownContainer"] h2,
            div[data-testid="stMarkdownContainer"] h3,
            div[data-testid="stMarkdownContainer"] h4 {
                color: #12324e !important;
                font-weight: 800 !important;
            }
            div[data-testid="stMarkdownContainer"] p,
            div[data-testid="stMarkdownContainer"] li,
            div[data-testid="stMarkdownContainer"] span {
                color: #395166;
            }
            .hero-card p,
            .result-card p,
            .info-card p {
                color: #395166;
                margin-bottom: 0;
                line-height: 1.65;
            }
            .result-card {
                border: 1px solid rgba(13, 110, 253, 0.16);
                background: linear-gradient(135deg, rgba(255, 255, 255, 0.96), rgba(227, 240, 255, 0.92));
                margin-top: 1rem;
            }
            .result-label {
                color: #2b6cb0;
                font-size: 0.9rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                margin-bottom: 0.25rem;
            }
            .info-title {
                color: #12324e;
                font-size: 1.02rem;
                font-weight: 700;
                margin-bottom: 0.35rem;
            }
            div[data-testid="stMetric"] {
                background: rgba(255, 255, 255, 0.98);
                border: 1px solid rgba(18, 50, 78, 0.12);
                border-radius: 18px;
                padding: 0.9rem 1rem;
                box-shadow: 0 10px 24px rgba(18, 50, 78, 0.08);
            }
            div[data-testid="stMetricLabel"] p,
            div[data-testid="stMetricLabel"] label,
            div[data-testid="stMetricLabel"] div {
                color: #486377 !important;
                font-weight: 700 !important;
                opacity: 1 !important;
            }
            div[data-testid="stMetricValue"],
            div[data-testid="stMetricValue"] > div,
            div[data-testid="stMetricValue"] p {
                color: #17324d !important;
                font-weight: 800 !important;
            }
            div[data-testid="stMetricDelta"] {
                color: #1d6fd7 !important;
            }
            div[data-testid="stForm"] {
                background: rgba(255, 255, 255, 0.92);
                border: 1px solid rgba(18, 50, 78, 0.10);
                border-radius: 22px;
                padding: 1rem 1rem 0.5rem 1rem;
                box-shadow: 0 18px 38px rgba(18, 50, 78, 0.09);
            }
            .stButton button,
            div[data-testid="stFormSubmitButton"] button {
                background: linear-gradient(135deg, #1f9d72 0%, #2671d9 100%);
                color: white;
                border: none;
                border-radius: 999px;
                font-weight: 700;
                padding: 0.72rem 1.2rem;
                box-shadow: 0 14px 24px rgba(38, 113, 217, 0.22);
            }
            .stButton button:hover,
            div[data-testid="stFormSubmitButton"] button:hover {
                color: white;
                transform: translateY(-1px);
            }
            .stSelectbox label,
            .stSlider label {
                font-weight: 700;
                color: #17324d !important;
            }
            .stSelectbox div[data-baseweb="select"] > div {
                background: rgba(255, 255, 255, 0.98) !important;
                border: 1px solid rgba(18, 50, 78, 0.14) !important;
                color: #17324d !important;
            }
            .stSelectbox div[data-baseweb="select"] span,
            .stSelectbox div[data-baseweb="select"] input,
            .stNumberInput input,
            .stTextInput input {
                color: #17324d !important;
            }
            .stSelectbox svg {
                fill: #17324d !important;
            }
            .stSlider [data-testid="stThumbValue"] {
                color: #17324d !important;
            }
            div[data-testid="stAlert"] {
                color: #17324d;
            }
            div[data-testid="stAlert"] p,
            div[data-testid="stAlert"] span {
                color: #2c5f93 !important;
                font-weight: 600;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def resolve_asset(*preferred_names: str, wildcard: str | None = None) -> Path:
    for name in preferred_names:
        candidate = BASE_DIR / name
        if candidate.exists():
            return candidate

    if wildcard:
        matches = sorted(BASE_DIR.glob(wildcard))
        if matches:
            return matches[0]

    searched = ", ".join(preferred_names) if preferred_names else wildcard or "unknown"
    raise FileNotFoundError(f"找不到需要的檔案：{searched}")


def get_scaler_path() -> Path:
    return resolve_asset(*SCALER_PRIORITY, wildcard="*scaler*.joblib")


@st.cache_resource(show_spinner=False)
def load_artifact(path_str: str):
    return joblib.load(path_str)


@st.cache_data(show_spinner=False)
def get_feature_config():
    iris = load_iris()
    feature_matrix = iris.data

    feature_config = []
    for index, (label, english_label) in enumerate(FEATURE_TEXT):
        values = feature_matrix[:, index]
        feature_config.append(
            {
                "index": index,
                "label": f"{label} ({english_label})",
                "short_label": label,
                "min": float(np.floor(values.min() * 10) / 10),
                "max": float(np.ceil(values.max() * 10) / 10),
                "default": float(np.round(values.mean(), 1)),
                "step": 0.1,
            }
        )
    return feature_config


def predict_species(model_name: str, feature_values: list[float]):
    model_path = resolve_asset(MODEL_FILES[model_name])
    scaler_path = get_scaler_path()

    model = load_artifact(str(model_path))
    scaler = load_artifact(str(scaler_path))

    raw_input = np.array([feature_values], dtype=float)
    scaled_input = scaler.transform(raw_input)
    prediction = int(model.predict(scaled_input)[0])

    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(scaled_input)[0]

    return {
        "prediction": prediction,
        "scaled_input": scaled_input[0],
        "probabilities": probabilities,
        "model_path": model_path,
        "scaler_path": scaler_path,
    }


def render_prediction(feature_config, feature_values, selected_model) -> None:
    st.markdown("### 輸入特徵概覽")
    preview_columns = st.columns(2, gap="medium")
    for index, feature in enumerate(feature_config):
        with preview_columns[index % 2]:
            st.metric(feature["short_label"], f"{feature_values[index]:.1f} cm")

    scaler_path = None
    try:
        scaler_path = get_scaler_path()
    except FileNotFoundError:
        pass

    scaler_name = scaler_path.name if scaler_path else "尚未找到標準化器"
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-title">模型與標準化流程</div>
            <p>目前選擇模型：<strong>{selected_model}</strong></p>
            <p>標準化器載入順序：<strong>scaler_iris.joblib</strong> 優先，其次是 <strong>scaler.joblib</strong>，最後會自動搜尋其他 scaler 檔案。</p>
            <p>目前偵測到的標準化器：<strong>{scaler_name}</strong></p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Iris 分類模型預測 APP",
        page_icon="AI",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_styles()

    st.markdown(
        """
        <div class="hero-card">
            <div class="eyebrow">Streamlit Classifier Demo</div>
            <h1>Iris 分類模型預測 APP</h1>
            <p>選擇 KNN、羅吉斯迴歸、高斯貝葉斯或 XGBoost，輸入 iris 的四個特徵後，系統會先套用你的標準化器，再輸出預測品種與模型信心值。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    feature_config = get_feature_config()
    selected_model = "KNN"
    feature_values: list[float] = []
    submitted = False

    left_column, right_column = st.columns([1.08, 0.92], gap="large")

    with left_column:
        st.markdown("### 模型設定")
        selected_model = st.selectbox(
            "請選擇分類模型",
            list(MODEL_FILES.keys()),
            help="四種模型都會讀取對應的 joblib 檔案並進行預測。",
        )

        with st.form("iris_prediction_form", clear_on_submit=False):
            st.markdown("### Iris 特徵輸入")
            slider_columns = st.columns(2, gap="medium")
            for index, feature in enumerate(feature_config):
                with slider_columns[index % 2]:
                    feature_values.append(
                        st.slider(
                            feature["label"],
                            min_value=feature["min"],
                            max_value=feature["max"],
                            value=feature["default"],
                            step=feature["step"],
                        )
                    )

            submitted = st.form_submit_button("開始預測", use_container_width=True)

    with right_column:
        render_prediction(feature_config, feature_values, selected_model)

        if submitted:
            try:
                prediction_result = predict_species(selected_model, feature_values)
            except FileNotFoundError as exc:
                st.error(f"載入模型或標準化器失敗：{exc}")
                return
            except Exception as exc:
                st.error(f"預測過程發生錯誤：{exc}")
                return

            predicted_class = prediction_result["prediction"]
            predicted_label = SPECIES_LABELS.get(predicted_class, f"未知類別 {predicted_class}")
            model_filename = prediction_result["model_path"].name
            scaler_filename = prediction_result["scaler_path"].name

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">預測結果</div>
                    <h2>{predicted_label}</h2>
                    <p>使用模型：<strong>{selected_model}</strong>（{model_filename}）</p>
                    <p>標準化器：<strong>{scaler_filename}</strong></p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            probabilities = prediction_result["probabilities"]
            summary_columns = st.columns(3, gap="medium")
            summary_columns[0].metric("類別編號", str(predicted_class))
            summary_columns[1].metric("模型檔案", model_filename)
            if probabilities is not None:
                summary_columns[2].metric("最高信心值", f"{float(np.max(probabilities)) * 100:.1f}%")
            else:
                summary_columns[2].metric("標準化器", scaler_filename)

            st.markdown("### 標準化後特徵")
            scaled_columns = st.columns(2, gap="medium")
            for index, feature in enumerate(feature_config):
                with scaled_columns[index % 2]:
                    st.metric(feature["short_label"], f"{prediction_result['scaled_input'][index]:.2f}")

            if probabilities is not None:
                st.markdown("### 類別信心值")
                probability_columns = st.columns(3, gap="medium")
                for index, label in SPECIES_LABELS.items():
                    with probability_columns[index]:
                        probability_columns[index].metric(label, f"{float(probabilities[index]) * 100:.1f}%")
        else:
            st.info("調整特徵後按下「開始預測」，右側會顯示 iris 品種與模型輸出結果。")


if __name__ == "__main__":
    main()
