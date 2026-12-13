"""Local Gradio demo for the phishing email classifiers."""

import argparse
import json
import logging
import re
import sys
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from html import unescape
from importlib.util import find_spec
from pathlib import Path

import gradio as gr
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import Predictor, load_model
from src.preprocess import clean_text, extract_urls, html_to_text


LOGGER = logging.getLogger(__name__)
MAX_EML_BYTES = 2 * 1024 * 1024
EXAMPLES_PATH = ROOT / "app" / "examples" / "examples.json"
MODEL_NAMES = {"tfidf_lr": "TF-IDF + LR", "bilstm": "BiLSTM", "distilbert": "DistilBERT"}


def read_eml(path: str | Path) -> tuple[str, str, str, list[list[str]]]:
    """Read the body and attachment metadata from a size-limited EML file."""
    path = Path(path)
    if path.suffix.lower() != ".eml":
        raise ValueError("Lütfen uzantısı .eml olan bir dosya yükleyin.")
    with path.open("rb") as file:
        raw = file.read(MAX_EML_BYTES + 1)
    if len(raw) > MAX_EML_BYTES:
        raise ValueError(".eml dosyası en fazla 2 MB olabilir.")

    message = BytesParser(policy=policy.default).parsebytes(raw)
    bodies: dict[str, EmailMessage] = {}
    attachments: list[list[str]] = []

    def collect(part: EmailMessage, allow_body: bool = True) -> None:
        mime_type = part.get_content_type()
        filename = part.get_filename()
        if part.is_attachment() or filename is not None or mime_type.startswith("message/"):
            attachments.append([filename or "Adsız ek", mime_type])
            return
        if part.is_multipart():
            children = list(part.iter_parts())
            if mime_type == "multipart/related" and children:
                start = part.get_param("start")
                root = next((child for child in children if start and child["Content-ID"] == start), children[0])
                for child in children:
                    collect(child, allow_body and child is root)
            else:
                for child in children:
                    collect(child, allow_body)
        elif allow_body and mime_type in ("text/plain", "text/html"):
            bodies.setdefault(mime_type, part)

    collect(message)
    subject = str(message.get("Subject", ""))
    plaintext = bodies.get("text/plain")
    html = bodies.get("text/html")
    plain_body = read_text_part(plaintext) if plaintext is not None else ""
    markup = read_text_part(html) if html is not None else ""
    body = plain_body if plain_body.strip() else html_to_text(markup).strip()
    return subject, body, f"{plain_body}\n{unescape(markup)}", attachments


def read_text_part(part: EmailMessage) -> str:
    """Decode the selected body even when its declared charset is unknown."""
    try:
        return part.get_content(errors="replace")
    except LookupError:
        return part.get_payload(decode=True).decode("utf-8", errors="replace")


def defang_urls(subject: str, body: str) -> str:
    """Format detected URLs as inert text, preserving their order."""
    urls = []
    for url in dict.fromkeys(extract_urls(subject, body)):
        url = re.sub(r"^http(s?)://", r"hxxp\1://", url, flags=re.I)
        url = re.sub(r"^ftp://", "fxp://", url, flags=re.I)
        urls.append(url.replace(".", "[.]"))
    return "\n".join(urls) or "Bağlantı bulunamadı."


def tfidf_contributions(pipeline: Pipeline, text: str) -> list[list[str | float]]:
    """Return the ten strongest signed token contributions to phishing log-odds."""
    (_, vectorizer), (_, classifier) = pipeline.steps
    features = vectorizer.transform([text]).tocsr()
    names = vectorizer.get_feature_names_out()
    ranked = sorted(
        ((str(names[i]), float(classifier.coef_[0, i] * value)) for i, value in zip(features.indices, features.data)),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    return [[token, score] for token, score in ranked[:10]]


def load_models() -> tuple[dict[str, Predictor], list[str]]:
    """Load each available run through the project's existing inference entry point."""
    models: dict[str, Predictor] = {}
    notes: list[str] = []
    for run_name, title in MODEL_NAMES.items():
        if not Path("models", run_name).is_dir():
            notes.append(f"{title}: model dosyaları bulunamadı.")
            continue
        if run_name != "tfidf_lr" and find_spec("torch") is None:
            notes.append(f"{title}: PyTorch kurulu değil.")
            continue
        try:
            models[run_name] = load_model(run_name)
        except ImportError:
            LOGGER.exception("Missing dependency for %s", run_name)
            notes.append(f"{title}: gerekli Python paketi yüklenemedi.")
        except (OSError, ValueError, RuntimeError, KeyError):
            LOGGER.exception("Could not load %s", run_name)
            notes.append(f"{title}: model dosyaları veya doğrulama eşiği yüklenemedi.")
    return models, notes


def predict(subject: str, body: str, eml_path: str | None, models: dict[str, Predictor]) -> dict:
    """Preprocess one email, score available models and prepare the explanations."""
    attachments: list[list[str]] = []
    url_body = body
    if eml_path:
        subject, body, url_body, attachments = read_eml(eml_path)

    cleaned = clean_text(subject, body)
    if not cleaned and not eml_path:
        raise ValueError("Analiz için bir konu veya e-posta metni girin.")
    scoring_models = models if cleaned else {}

    comparisons = []
    bars = {}
    for run_name, model in scoring_models.items():
        probability = float(model.predict_proba([cleaned])[0])
        decision = "PHISHING" if probability >= model.threshold else "MEŞRU"
        comparisons.append([MODEL_NAMES[run_name], round(probability, 3), round(model.threshold, 3), decision])
        bars[run_name] = {"PHISHING": probability}

    attention = []
    if model := scoring_models.get("bilstm"):
        weights = model.explain(cleaned)
        # BiLSTM attention is fairly flat (contextual hidden states), so min-max scale for visible contrast.
        low = min((weight for _, weight in weights), default=0.0)
        span = max((weight for _, weight in weights), default=0.0) - low
        attention = [(f"{token} ", (weight - low) / span) for token, weight in weights] if span > 0 else []

    baseline = scoring_models.get("tfidf_lr")
    return {
        "comparisons": comparisons,
        "bars": bars,
        "cleaned": cleaned,
        "urls": defang_urls(subject, url_body),
        "attachments": attachments,
        "attention": attention,
        "contributions": tfidf_contributions(baseline.model, cleaned) if baseline is not None else [],
    }


def build_demo() -> gr.Blocks:
    """Build the Turkish UI and bind its events."""
    models, notes = load_models()
    examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8")) if EXAMPLES_PATH.is_file() else []
    categories = {"Nazario": "Kimlik avı", "Nigerian_Fraud": "Ön ödeme dolandırıcılığı"}
    choices = []
    for index, example in enumerate(examples):
        source = example["source"]
        category = "Spam" if example["label"] is None else categories.get(source, "Meşru")
        choices.append((f"{category} · {source} · {example['subject']}", index))

    with gr.Blocks(title="E-posta Kimlik Avı Tespiti", analytics_enabled=False) as demo:
        gr.Markdown("# E-posta Kimlik Avı Tespiti")
        with gr.Row():
            with gr.Column(min_width=320):
                example_picker = gr.Dropdown(choices, label="Hazır örnekler", interactive=bool(choices))
                subject = gr.Textbox(label="Konu")
                body = gr.Textbox(label="E-posta metni", lines=9)
                with gr.Accordion(".eml dosyası yükle (isteğe bağlı)", open=False):
                    upload = gr.File(label=".eml dosyası (en fazla 2 MB)", file_types=[".eml"])
                    gr.Markdown("Bir `.eml` dosyası yüklerseniz analizde dosyanın konusu ve metni kullanılır.")
                submit = gr.Button("Analiz et", variant="primary")
            with gr.Column(min_width=360):
                comparison = gr.Dataframe(
                    value=[], label="Model karşılaştırması", interactive=False,
                    headers=["Model", "PHISHING olasılığı", "Doğrulama eşiği", "Karar"],
                    datatype=["str", "number", "number", "str"],
                )
                bars = {run: gr.Label(label=MODEL_NAMES[run], show_heading=False) for run in models}
                if notes:
                    gr.Markdown("\n".join(f"- {note}" for note in notes))

        with gr.Accordion("Bağlantılar ve ekler", open=False):
            urls = gr.Textbox(label="Etkisizleştirilmiş bağlantılar", lines=3, interactive=False)
            attachments = gr.Dataframe(
                value=[], headers=["Dosya adı", "MIME türü"], datatype=["str", "str"],
                label="E-posta ekleri", interactive=False,
            )
        with gr.Accordion("Temizlenmiş model girdisi", open=False):
            cleaned = gr.Textbox(label="Temizlenmiş metin", lines=5, interactive=False, show_label=False)
        with gr.Accordion("BiLSTM dikkat ağırlıkları", open=True, visible="bilstm" in models):
            gr.Markdown("Renkler göreli dikkat ağırlığını gösterir: en düşük ağırlık 0, en yüksek 1 olacak şekilde ölçeklenir.")
            attention = gr.HighlightedText(show_label=False, show_inline_category=False, interactive=False)
        with gr.Accordion("TF-IDF + LR kelime katkıları", open=True, visible="tfidf_lr" in models):
            gr.Markdown("Pozitif katkılar PHISHING olasılığını artırır, negatif katkılar azaltır.")
            contributions = gr.Dataframe(
                value=[], headers=["Kelime veya kelime çifti", "Katsayı × TF-IDF"],
                datatype=["str", "number"], interactive=False, show_label=False,
            )

        def select_example(index: int | None):
            if index is None:
                return gr.skip(), gr.skip(), gr.skip()
            example = examples[index]
            return example["subject"], example["body"], None

        def analyze(subject: str, body: str, file: str | None):
            try:
                result = predict(subject, body, file, models)
            except ValueError as error:
                raise gr.Error(str(error)) from error
            except (OSError, RecursionError) as error:
                raise gr.Error(".eml dosyası okunamadı.") from error
            if not result["cleaned"]:
                gr.Info("Dosyada analiz edilebilecek konu veya e-posta metni bulunamadı.")
            return [
                result["comparisons"], *(result["bars"].get(run) for run in bars), result["cleaned"],
                result["urls"], result["attachments"], result["attention"], result["contributions"],
            ]

        example_picker.input(select_example, example_picker, [subject, body, upload], api_visibility="private")
        submit.click(
            analyze, [subject, body, upload],
            [comparison, *bars.values(), cleaned, urls, attachments, attention, contributions],
            api_name="analiz_et",
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="E-posta kimlik avı tespit demosunu başlatır.")
    parser.add_argument("--share", action="store_true", help="Google Colab için bir paylaşım bağlantısı açar.")
    args = parser.parse_args()
    demo = build_demo()
    demo.launch(server_name="127.0.0.1", share=args.share, max_file_size=MAX_EML_BYTES)


if __name__ == "__main__":
    main()
