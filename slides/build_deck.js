// Builds slides/phishing_detection.pptx from the committed results.
// Re-run after new results arrive:  cd slides && node build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const QRCode = require("qrcode");

const ROOT = path.resolve(__dirname, "..");
const R = (p) => path.join(ROOT, p);
const exists = (p) => fs.existsSync(R(p));

// ---------- data ----------
function readSummary() {
  const rows = {};
  if (!exists("results/summary.csv")) return rows;
  const [head, ...lines] = fs.readFileSync(R("results/summary.csv"), "utf8").replace(/\r/g, "").trim().split("\n");
  const cols = head.split(",");
  for (const line of lines) {
    const v = line.split(",");
    const o = {};
    cols.forEach((c, i) => (o[c] = i === 0 ? v[i] : Number(v[i])));
    rows[o.run_name] = o;
  }
  return rows;
}
const S = readSummary();
const MODELS = [
  { key: "tfidf_lr", name: "TF-IDF + LR", color: "257DE0" },
  { key: "bilstm", name: "BiLSTM + Attention", color: "00B894" },
  { key: "distilbert", name: "DistilBERT", color: "6A4CE2" },
];
const XS = [
  { key: "xs_train_nazario", label: "Nazario → Nigerian" },
  { key: "xs_train_nigerian", label: "Nigerian → Nazario" },
  { key: "xs_holdout_ceas", label: "CEAS hiç görülmedi" },
];
const have = (run) => Boolean(S[run]);
const avail = MODELS.filter((m) => have(m.key));
const fmt = (run, metric, d = 3) => (have(run) ? S[run][metric].toFixed(d).replace(".", ",") : "—");
const pct = (x, d = 1) => (x * 100).toFixed(d).replace(".", ",") + "%";

// ---------- theme ----------
const NAVY = "14213D", ORANGE = "F47230", BLUE = "257DE0", INK = "1B1F24", MUTED = "5F6B7A";
const TINT = "F2F4F8", WHITE = "FFFFFF", LINE = "D9DEE7", GREEN = "008A17", RED = "C8382B";
const HEAD = "Cambria", BODY = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.author = "Derin Öğrenme Dönem Projesi";
pres.title = "Phishing E-posta Tespiti";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: WHITE },
  objects: [],
  slideNumber: { x: 9.3, y: 5.25, w: 0.45, h: 0.25, fontFace: BODY, fontSize: 10, color: MUTED, align: "right" },
});
pres.defineSlideMaster({ title: "DARK", background: { color: NAVY }, objects: [] });

function frame(slide, section, title) {
  slide.addText(section.toUpperCase(), {
    x: 0.5, y: 0.22, w: 6, h: 0.28, fontFace: BODY, fontSize: 11, bold: true, color: ORANGE,
    charSpacing: 1, margin: 0, isTextBox: true,
  });
  slide.addText(title, {
    x: 0.5, y: 0.48, w: 9, h: 0.62, fontFace: HEAD, fontSize: 26, bold: true, color: INK,
    margin: 0, valign: "middle", isTextBox: true,
  });
}
function card(slide, x, y, w, h, fill = TINT) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08 });
}
function numberDot(slide, x, y, n, color = ORANGE) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.34, h: 0.34, fill: { color }, line: { color } });
  slide.addText(String(n), { x, y, w: 0.34, h: 0.34, fontFace: BODY, fontSize: 13, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
}
function text(slide, t, o) {
  slide.addText(t, Object.assign({ fontFace: BODY, fontSize: 14, color: INK, margin: 0, valign: "top", isTextBox: true }, o));
}
function image(slide, rel, x, y, w, h, fallback) {
  if (exists(rel)) {
    slide.addImage({ path: R(rel), x, y, w, h, sizing: { type: "contain", w, h } });
  } else {
    card(slide, x, y, w, h, "FFF4EE");
    text(slide, fallback || `Bekleniyor: ${rel}`, { x: x + 0.2, y: y + h / 2 - 0.2, w: w - 0.4, h: 0.4, fontSize: 12, color: ORANGE, align: "center" });
  }
}
function imgSize(rel, maxW, maxH) { // keep aspect ratio of a PNG
  const b = fs.readFileSync(R(rel));
  const w = b.readUInt32BE(16), h = b.readUInt32BE(20);
  const s = Math.min(maxW / w, maxH / h);
  return { w: w * s, h: h * s };
}

// =====================================================================
// 1 — Problem (title + group + why it matters)
// =====================================================================
{
  const s = pres.addSlide({ masterName: "DARK" });
  text(s, "DERİN ÖĞRENME DÖNEM PROJESİ · 1 · PROBLEM TANIMI", { x: 0.5, y: 0.35, w: 9, h: 0.3, fontSize: 11, bold: true, color: ORANGE, charSpacing: 1 });
  s.addText("Phishing E-posta Tespiti", { x: 0.5, y: 0.7, w: 9, h: 0.75, fontFace: HEAD, fontSize: 38, bold: true, color: WHITE, margin: 0, isTextBox: true });
  text(s, "Model phishing'i mi öğreniyor, yoksa veri setini mi?", { x: 0.5, y: 1.42, w: 9, h: 0.4, fontSize: 18, italic: true, color: "CADCFC" });
  text(s, "Görev: e-posta metninden (konu + gövde) ikili sınıflandırma — phishing / dolandırıcılık (1) vs. meşru (0). " +
    "Çıktı: olasılık + doğrulama setinde seçilmiş eşik ile karar, canlı demo.",
    { x: 0.5, y: 1.95, w: 5.0, h: 0.9, fontSize: 13, color: WHITE });

  // group table
  const rows = [
    [{ text: "Ad Soyad", options: { bold: true } }, { text: "Öğrenci No", options: { bold: true } }, { text: "Görev", options: { bold: true } }],
    ["Muhammet Burak ASARCIKLI", "23120205038", "Veri hazırlama, sızıntı analizi"],
    ["Kerem Yılmaz", "23120205035", "Model eğitimi, deneyler"],
    ["Salih Kerim Aslan", "23120205009", "Demo, sunum, dokümantasyon"],
  ];
  s.addTable(rows, { x: 0.4, y: 3.0, w: 5.45, colW: [2.15, 1.05, 2.25], fontFace: BODY, fontSize: 10.5, color: WHITE,
    border: { type: "solid", pt: 0.5, color: "3A4A6B" }, fill: { color: "1D2C50" }, rowH: 0.36, margin: 0.06 });

  const stats = [
    ["193.407", "phishing/spoofing şikâyeti — en sık suç türü", "FBI IC3, 2024"],
    ["2,77 milyar $", "e-posta tabanlı BEC dolandırıcılık kaybı", "FBI IC3, 2024"],
    ["%68", "veri ihlallerinde insan faktörü", "Verizon DBIR, 2024"],
  ];
  stats.forEach(([big, lbl, src], i) => {
    const y = 1.95 + i * 1.12;
    card(s, 6.0, y, 3.5, 0.98, "1D2C50");
    text(s, big, { x: 6.2, y: y + 0.08, w: 3.2, h: 0.48, fontFace: HEAD, fontSize: 26, bold: true, color: ORANGE });
    text(s, lbl, { x: 6.2, y: y + 0.55, w: 3.2, h: 0.25, fontSize: 11, color: WHITE });
    text(s, src, { x: 6.2, y: y + 0.76, w: 3.2, h: 0.2, fontSize: 9, color: "9FB0CC" });
  });
  s.addNotes(
    "Phishing, kullanıcıyı kandırarak parola, kart bilgisi veya para transferi elde etmeye çalışan e-postalardır. " +
    "FBI IC3 2024 raporunda en çok şikâyet edilen suç türü; e-posta tabanlı BEC kayıpları 2,77 milyar dolar. " +
    "Projede e-posta metninden phishing/dolandırıcılık tespiti yapıyoruz. Ana sorumuz: popüler veri setlerinde raporlanan %99 başarı, " +
    "modelin phishing'i mi yoksa verinin hangi kaynaktan geldiğini mi öğrendiğini gösteriyor?");
}

// =====================================================================
// 2 — Dataset
// =====================================================================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  frame(s, "1 · Problem tanımı — veri seti", "Veri seti: 6 corpus, spam ≠ phishing");
  const sz = imgSize("results/figures/data_sources.png", 5.3, 2.75);
  s.addImage({ path: R("results/figures/data_sources.png"), x: 0.4, y: 1.25, w: sz.w, h: sz.h });
  card(s, 0.5, 4.2, 5.1, 0.95);
  text(s, [
    { text: "42.829 e-posta", options: { bold: true } },
    { text: "  ·  4.781 phishing  ·  38.048 meşru  ·  oran ≈ 1 : 8", options: { breakLine: true } },
    { text: "Kaggle “Phishing Email Dataset” (Al-Subaiey vd., 2024); kaynak bazlı 6 CSV kullanıldı (birleşik dosya kaynağı kaybettiriyor).", options: { color: MUTED, fontSize: 10.5 } },
  ], { x: 0.65, y: 4.3, w: 4.85, h: 0.8, fontSize: 13 });

  const steps = [
    ["Etiket kararı", "Nazario + Nigerian → 1; diğer 4 corpus'un meşru e-postaları → 0. 31.007 genel spam eğitimden çıkarıldı (ayrı analiz)."],
    ["Biçim birleştirme", "HTML→metin, küçük harf, URL→<url>, e-posta→<email>, rakam→0, corpus adları maskelendi (jose@monkey.org, enron…)."],
    ["Tekrar temizliği", "1.646 birebir kopya silindi; MinHash LSH (Jaccard ≥ 0,9) ile 2.066 e-posta yakın-kopya grubunda."],
    ["Bölme", "%70 / 15 / 15, yakın-kopya grubu bölünmeden, kaynağa göre tabakalı, seed 42 → split dosyaları repoda."],
  ];
  steps.forEach(([h, b], i) => {
    const y = 1.3 + i * 0.98;
    numberDot(s, 5.95, y, i + 1);
    text(s, h, { x: 6.42, y: y - 0.02, w: 3.1, h: 0.28, fontSize: 14, bold: true });
    text(s, b, { x: 6.42, y: y + 0.26, w: 3.1, h: 0.66, fontSize: 10.5, color: MUTED });
  });
  s.addNotes(
    "Kaggle setinde label 1 'spam (phishing)' olarak tanımlanıyor ama 4 corpus'ta 1 aslında genel reklam spam'i. " +
    "Örnekleri okuyarak doğruladık: Nazario ve Nigerian satırlarının tamamı 1. Biz spam'i phishing saymadık. " +
    "Bunun sonucu: tüm pozitifler 2 kaynaktan, tüm negatifler 4 başka kaynaktan geliyor — kaynak etiketle birebir örtüşüyor. " +
    "Bu yüzden biçimleri birleştirdik, corpus'a özgü isimleri maskeledik, yakın kopyaları aynı bölmede tuttuk. " +
    "Sınıf oranı 1:8 olduğu için doğruluk yerine PR-AUC, precision, recall ve F1 raporluyoruz.");
}

// =====================================================================
// 3 — Related work: classical
// =====================================================================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  frame(s, "2 · Yapılan çalışmalar — klasik yaklaşımlar", "Klasik yöntemler: hızlı ama kırılgan");
  const cards = [
    ["Kara liste / itibar", "Bilinen kötü URL, alan adı, IP listeleri.",
      "Çok düşük yanlış alarm, ucuz", "Sıfırıncı gün saldırılarını kaçırır; basit gizleme ile atlatılır (Oest vd., 2019; 2020)"],
    ["Kural / sezgisel filtre", "SpamAssassin: elle yazılmış kurallar + Bayes skoru.",
      "Yorumlanabilir, hızlı", "Sürekli bakım ister; öğrenen modellerin gerisinde (Fette vd., 2007)"],
    ["ML + elle özellik", "PILFER: URL/IP/HTML özellikleri + sınıflandırıcı (Fette vd., 2007); 6 ML ailesi karşılaştırması (Abu-Nimeh vd., 2007).",
      ">%96 tespit, ~%0,1 yanlış alarm", "Özellik mühendisliği; başlık/URL silinince çöker"],
    ["TF-IDF + doğrusal model", "Kelime ağırlıkları + SVM/LR. Bizim veri setimizde (Al-Subaiey vd., 2024).",
      "%99,1 doğruluk, çok hızlı", "Bağlam yok; rastgele bölmede kaynak ipuçlarını ezberleyebilir"],
  ];
  cards.forEach(([h, d, plus, minus], i) => {
    const x = 0.5 + (i % 2) * 4.6, y = 1.3 + Math.floor(i / 2) * 1.98;
    card(s, x, y, 4.4, 1.82);
    text(s, h, { x: x + 0.2, y: y + 0.14, w: 4.0, h: 0.3, fontSize: 15, bold: true, fontFace: HEAD });
    text(s, d, { x: x + 0.2, y: y + 0.48, w: 4.0, h: 0.55, fontSize: 11, color: MUTED });
    text(s, [{ text: "+ ", options: { bold: true, color: GREEN } }, { text: plus }], { x: x + 0.2, y: y + 1.05, w: 4.0, h: 0.28, fontSize: 11.5 });
    text(s, [{ text: "− ", options: { bold: true, color: RED } }, { text: minus }], { x: x + 0.2, y: y + 1.33, w: 4.0, h: 0.45, fontSize: 11.5 });
  });
  s.addNotes(
    "Klasik yaklaşımlar dört grupta: kara listeler, kural tabanlı filtreler, elle tasarlanmış özelliklerle ML, ve TF-IDF + doğrusal modeller. " +
    "Önemli nokta: bizim kullandığımız veri setini yayımlayan çalışma TF-IDF + SVM ile %99,1 doğruluk raporluyor. " +
    "Biz TF-IDF + LR'yi klasik referans model olarak kullanıyoruz.");
}

// =====================================================================
// 4 — Related work: deep learning + dataset bias
// =====================================================================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  frame(s, "2 · Yapılan çalışmalar — derin öğrenme", "Derin öğrenme: yüksek skorlar, sorgulanan genelleme");
  const H = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const rows = [
    [H("Çalışma"), H("Yöntem"), H("Raporlanan sonuç"), H("Zayıf yön")],
    ["Fang vd., 2019 (THEMIS)", "RCNN + attention, karakter + kelime", "%99,85 doğruluk", "Tek corpus, rastgele bölme"],
    ["Halgaš vd., 2020", "2 katmanlı LSTM, zamansal bölme", "F1 0,986 → 0,967 (Enron+Nazario)", "Veri birleşimi değişince düşüş"],
    ["Uddin vd., 2024", "DistilBERT + LIME açıklama", "F1 0,98", "Tek Kaggle seti"],
    ["Jamal vd., 2024 (IPSDM)", "DistilBERT / RoBERTa, 3 sınıf", "F1 0,971 dengeli → 0,621 dengesiz", "Dengesizliğe çok duyarlı"],
    ["Koide vd., 2024", "GPT-4 (LLM) ile tespit", "%99,7; eski dedektörler yeni e-postada %55–60", "Maliyet, gecikme, gizlilik"],
    ["Toth vd., 2025 (PhishFuzzer)", "Phishing / spam / meşru ayrımı", "Veri setleri arası 40 puana kadar düşüş", "LLM üretimi sentetik veri"],
  ];
  s.addTable(rows, { x: 0.5, y: 1.28, w: 9.0, colW: [2.05, 2.45, 2.55, 1.95], fontFace: BODY, fontSize: 10.5, color: INK,
    border: { type: "solid", pt: 0.5, color: LINE }, rowH: 0.36, margin: 0.05, valign: "middle" });
  card(s, 0.5, 4.32, 9.0, 0.82, "FFF1E9");
  text(s, [
    { text: "Boşluk → bizim katkımız: ", options: { bold: true, color: ORANGE } },
    { text: "(1) spam ≠ phishing etiket ayrımı, (2) kaynak sızıntısı testi ve maskeleme, (3) kaynaklar arası test ile genellemenin ölçülmesi, " +
      "(4) üç mimarinin aynı veri, aynı bölme ve aynı eşik protokolüyle karşılaştırılması." },
  ], { x: 0.7, y: 4.42, w: 8.6, h: 0.65, fontSize: 12.5 });
  s.addNotes(
    "Derin öğrenme çalışmaları %98-99 üzeri skorlar raporluyor. Ama Halgaš veri birleşimi değişince, Jamal dengesiz veride, Koide ve Toth ise " +
    "yeni veya farklı veri setinde ciddi düşüş gösteriyor. Das vd. 2020 sistematik incelemesi de veri kalitesini en büyük sorunlardan biri olarak görüyor. " +
    "Bizim katkımız bu boşluğa yönelik: etiket semantiğini düzeltmek ve kaynak değişince ne olduğunu ölçmek.");
}

// =====================================================================
// 5 — Our solution: architectures
// =====================================================================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  frame(s, "3 · Kendi çözümümüz — mimari", "Üç mimari, aynı girdi, aynı protokol");
  const cols = [
    { m: MODELS[0], role: "Klasik referans", arch: ["Kelime 1–2 gram TF-IDF (50.000 özellik)", "Logistic Regression, class_weight = balanced", "C ∈ {0,1; 1; 10} → val PR-AUC"],
      why: "Hızlı, yorumlanabilir taban çizgisi; bağlam yok, sadece kelime ağırlıkları." },
    { m: MODELS[1], role: "Sıfırdan eğitilen RNN", arch: ["Embedding 128 (sözlük 30.000)", "2 katman BiLSTM, 128 gizli birim, dropout 0,3", "Additive attention pooling → sigmoid"],
      why: "E-posta sıralı bir metin: ileri + geri bağlam; attention hangi kelimelere bakıldığını gösterir." },
    { m: MODELS[2], role: "Ön-eğitimli Transformer", arch: ["distilbert-base-uncased: 6 katman, 768 boyut", "12 attention başlığı, ~66 M parametre", "[CLS] → doğrusal sınıflandırıcı (2 sınıf)"],
      why: "Self-attention tüm metni birlikte görür: aciliyet + tehdit + parola isteği gibi uzak ipuçlarını bağlar." },
  ];
  cols.forEach((c, i) => {
    const x = 0.5 + i * 3.05, y = 1.3, w = 2.85;
    card(s, x, y, w, 3.2);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.2, w: 0.22, h: 0.22, fill: { color: c.m.color }, line: { color: c.m.color } });
    text(s, c.m.name, { x: x + 0.52, y: y + 0.14, w: w - 0.6, h: 0.34, fontSize: 15, bold: true, fontFace: HEAD });
    text(s, c.role, { x: x + 0.2, y: y + 0.52, w: w - 0.4, h: 0.26, fontSize: 11, italic: true, color: MUTED });
    text(s, c.arch.map((a, j) => ({ text: a, options: { bullet: { indent: 12 }, breakLine: j < c.arch.length - 1 } })),
      { x: x + 0.2, y: y + 0.85, w: w - 0.35, h: 1.3, fontSize: 11, paraSpaceAfter: 3 });
    text(s, [{ text: "Neden: ", options: { bold: true, color: ORANGE } }, { text: c.why }], { x: x + 0.2, y: y + 2.2, w: w - 0.35, h: 0.95, fontSize: 11 });
  });
  card(s, 0.5, 4.65, 9.0, 0.55, "E9F1FC");
  text(s, "Girdi: konu + gövde → src/preprocess.clean_text (eğitimde ve demoda aynı fonksiyon) → BiLSTM 300 baş + 100 son token, DistilBERT 127 baş + 127 son token (phishing ipuçları çoğu zaman e-postanın sonunda).",
    { x: 0.7, y: 4.72, w: 8.6, h: 0.45, fontSize: 11.5 });
  s.addNotes(
    "Üç mimariyi aynı temizlenmiş metin, aynı bölme ve aynı eşik seçimi kuralıyla karşılaştırıyoruz. " +
    "TF-IDF + LR klasik referans. BiLSTM + attention'ı sıfırdan eğittik: çift yönlü LSTM her kelimeyi önceki ve sonraki bağlamla temsil eder, " +
    "attention katmanı ağırlıklı ortalama alır ve demoda hangi kelimelerin karara etki ettiğini gösterir. " +
    "DistilBERT, BERT'in damıtılmış 6 katmanlı versiyonu; self-attention ile tüm token'lar birbirine bakar. " +
    "Uzun e-postalarda başı ve sonu birlikte alıyoruz çünkü link ve 'hesabınızı doğrulayın' gibi ifadeler genelde sonda.");
}

// =====================================================================
// 6 — Training process
// =====================================================================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  frame(s, "3 · Kendi çözümümüz — eğitim", "Eğitim süreci ve hiperparametreler");
  const H = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const rows = [
    [H(""), H("BiLSTM + Attention"), H("DistilBERT")],
    ["Kayıp", "BCEWithLogits, pos_weight = neg/pos ≈ 8", "Cross-entropy (2 sınıf)"],
    ["Optimizasyon", "Adam, lr 1e-3", "AdamW, lr 2e-5, wd 0,01, %10 warmup + lineer azalma"],
    ["Epoch / batch", "≤ 8 epoch, erken durdurma / 64", "3 epoch / 32, fp16 karışık hassasiyet"],
    ["Maks. uzunluk", "400 token (300 baş + 100 son)", "256 token (127 baş + 127 son)"],
    ["Seçim", "En iyi epoch: doğrulama PR-AUC", "En iyi epoch: doğrulama PR-AUC"],
    ["Donanım", "Google Colab T4 GPU", "Google Colab T4 GPU"],
  ];
  s.addTable(rows, { x: 0.5, y: 1.3, w: 5.7, colW: [1.25, 2.1, 2.35], fontFace: BODY, fontSize: 10.5, color: INK,
    border: { type: "solid", pt: 0.5, color: LINE }, rowH: 0.42, margin: 0.05, valign: "middle" });
  const proto = [
    ["Aynı veri", "Tüm modeller aynı train / val / test ID dosyalarını kullanır (seed 42)."],
    ["Eşik doğrulamada", "Eşik val setinde max F1 ile seçilip dondurulur; test sadece bir kez."],
    ["Sızıntı kontrolü", "Kaynağı tahmin eden TF-IDF probu → corpus adları maskelendi."],
    ["Kaynaklar arası test", "Bir phishing kaynağıyla eğit, diğerinde test et (+ CEAS'ı hiç görmeden)."],
  ];
  proto.forEach(([h, b], i) => {
    const y = 1.3 + i * 0.97;
    numberDot(s, 6.5, y, i + 1, NAVY);
    text(s, h, { x: 6.95, y: y - 0.02, w: 2.6, h: 0.28, fontSize: 13.5, bold: true });
    text(s, b, { x: 6.95, y: y + 0.26, w: 2.6, h: 0.62, fontSize: 10.5, color: MUTED });
  });
  s.addNotes(
    "Dengesizlik için BiLSTM'de pozitif sınıfa ağırlık verdik; DistilBERT'te ağırlık vermedik ama eşiği doğrulama setinde seçtiğimiz için 0,5 varsayımına bağlı değiliz. " +
    "Model seçimi ve eşik seçimi sadece doğrulama setinde; test setini hiçbir karar için kullanmadık. " +
    "Colab notebook'u split dosyalarını yeniden üretip repodakiyle birebir aynı olduğunu kontrol ediyor — tekrar üretilebilirlik.");
}

// =====================================================================
// 7 — Results: same distribution
// =====================================================================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  const allHigh = avail.every((m) => S[m.key].f1 > 0.95);
  frame(s, "4 · Elde edilen sonuçlar — aynı dağılım", allHigh ? "Aynı dağılımda tüm modeller ≈ %99" : "Aynı dağılımda test sonuçları");
  const metrics = [["precision", "Precision"], ["recall", "Recall"], ["f1", "F1"], ["pr_auc", "PR-AUC"]];
  const data = avail.map((m) => ({ name: m.name, labels: metrics.map((x) => x[1]), values: metrics.map((x) => Number(S[m.key][x[0]].toFixed(3))) }));
  const minV = Math.min(...data.flatMap((d) => d.values));
  s.addChart(pres.charts.BAR, data, {
    x: 0.4, y: 1.2, w: 5.4, h: 3.0, barDir: "col", barGapWidthPct: 60,
    chartColors: avail.map((m) => m.color), valAxisMinVal: minV > 0.9 ? 0.9 : 0, valAxisMaxVal: 1,
    valAxisLabelFormatCode: "0.00", showValue: true, dataLabelFormatCode: "0.000", dataLabelFontSize: 8, dataLabelPosition: "outEnd",
    dataLabelColor: INK, catAxisLabelColor: INK, valAxisLabelColor: MUTED, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 9,
    valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 10,
  });
  // confusion counts table
  const H = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } });
  const rows = [[H("Model"), H("FP"), H("FN"), H("Eşik")]].concat(
    avail.map((m) => [m.name, String(S[m.key].fp), String(S[m.key].fn), S[m.key].threshold.toFixed(2).replace(".", ",")]));
  s.addTable(rows, { x: 6.1, y: 1.3, w: 3.4, colW: [1.6, 0.55, 0.55, 0.7], fontFace: BODY, fontSize: 11, color: INK,
    border: { type: "solid", pt: 0.5, color: LINE }, rowH: 0.34, margin: 0.05, align: "center", valign: "middle" });
  text(s, `Test: ${have("tfidf_lr") ? S.tfidf_lr.tn + S.tfidf_lr.fp : "—"} meşru, ${have("tfidf_lr") ? S.tfidf_lr.tp + S.tfidf_lr.fn : "—"} phishing. FP = yanlış alarm, FN = kaçırılan phishing.`,
    { x: 6.1, y: 2.75, w: 3.4, h: 0.5, fontSize: 10.5, color: MUTED });
  if (exists("results/figures/training_curves_all.png")) {
    const sz = imgSize("results/figures/training_curves_all.png", 3.4, 1.75);
    s.addImage({ path: R("results/figures/training_curves_all.png"), x: 6.1, y: 3.3, w: sz.w, h: sz.h });
  }
  card(s, 0.5, 4.4, 5.3, 0.75, "FFF1E9");
  text(s, [{ text: "Ama: ", options: { bold: true, color: ORANGE } },
    { text: "basit TF-IDF bile ≈ %99. Bu skorun ne kadarı phishing bilgisi, ne kadarı kaynak ipucu? → kaynaklar arası test." }],
  { x: 0.7, y: 4.5, w: 5.0, h: 0.6, fontSize: 12 });
  s.addNotes(
    "Rastgele ama grup bazlı bölünmüş test setinde sonuçlar. " +
    avail.map((m) => `${m.name}: F1 ${fmt(m.key, "f1")}, PR-AUC ${fmt(m.key, "pr_auc")}, ${S[m.key].fp} yanlış alarm, ${S[m.key].fn} kaçırılan phishing.`).join(" ") +
    " BiLSTM'de 3. epoch'tan sonra doğrulama kaybı yükselirken eğitim kaybı düşmeye devam ediyor (aşırı öğrenme); erken durdurma 7. epoch'ta devreye girdi, en iyi epoch'u doğrulama PR-AUC ile seçtik. DistilBERT 3 epoch boyunca kararlı. " +
    "Bu kadar yüksek skor literatürle uyumlu ama bizim için bir uyarı işareti: aşağıdaki slayt bunu test ediyor.");
}

// =====================================================================
// 8 — Results: cross-source + error analysis
// =====================================================================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  frame(s, "4 · Elde edilen sonuçlar — genelleme ve hata analizi", "Phishing kaynağı değişince recall çöküyor");
  const cats = ["Aynı dağılım"].concat(XS.map((x) => x.label));
  const data = avail.map((m) => ({ name: m.name, labels: cats,
    values: [S[m.key].recall].concat(XS.map((x) => (have(`${x.key}_${m.key}`) ? S[`${x.key}_${m.key}`].recall : 0))).map((v) => Number(v.toFixed(3))) }));
  s.addChart(pres.charts.BAR, data, {
    x: 0.4, y: 1.15, w: 5.6, h: 3.25, barDir: "col", barGapWidthPct: 55, chartColors: avail.map((m) => m.color),
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showValue: true, dataLabelFormatCode: "0.00", dataLabelFontSize: 8,
    dataLabelPosition: "outEnd", dataLabelColor: INK, catAxisLabelColor: INK, valAxisLabelColor: MUTED, catAxisLabelFontSize: 10, valAxisLabelFontSize: 9,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
    valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 10,
    showValAxisTitle: true, valAxisTitle: "Test recall", valAxisTitleFontSize: 10, valAxisTitleColor: MUTED, valAxisTitleFontFace: "+mn-lt",
  });
  text(s, "Eşik her deneyde doğrulama setinde seçildi; test setine dokunulmadı. Nazario → Nigerian: eğitimde hiç Nigerian görülmedi.",
    { x: 0.5, y: 4.45, w: 5.5, h: 0.45, fontSize: 10, color: MUTED });

  // right column: auto-filled findings
  const best = (xs, metric) => avail.map((m) => [m, have(`${xs}_${m.key}`) ? S[`${xs}_${m.key}`][metric] : null]).filter((v) => v[1] !== null);
  const fnd = [];
  const nz = best("xs_train_nazario", "recall"), ng = best("xs_train_nigerian", "recall");
  if (nz.length) fnd.push(["Nazario → Nigerian", "recall " + nz.map(([m, v]) => `${m.name.split(" ")[0]} ${v.toFixed(2).replace(".", ",")}`).join(", ")]);
  if (ng.length) fnd.push(["Nigerian → Nazario", "recall " + ng.map(([m, v]) => `${m.name.split(" ")[0]} ${v.toFixed(2).replace(".", ",")}`).join(", ")]);
  const auc = best("xs_train_nazario", "roc_auc");
  if (auc.length) fnd.push(["Sıralama kısmen korunuyor", "ROC-AUC " + auc.map(([m, v]) => `${m.name.split(" ")[0]} ${v.toFixed(2).replace(".", ",")}`).join(", ") + " → sorun büyük ölçüde eşik/kalibrasyon kayması"]);
  const ce = best("xs_holdout_ceas", "fp");
  if (ce.length) fnd.push(["Görülmemiş meşru corpus (CEAS)", "yanlış alarm: " + ce.map(([m, v]) => `${m.name.split(" ")[0]} ${v}`).join(", ") + " / 2.568"]);
  // spam false alarms: share of generic spam predicted as phishing, per model
  const spamPct = {};
  if (exists("results/spam_false_alarm.csv")) {
    const [h, ...ls] = fs.readFileSync(R("results/spam_false_alarm.csv"), "utf8").replace(/\r/g, "").trim().split("\n");
    const c = h.split(",");
    for (const l of ls) {
      const v = l.split(","), m = v[c.indexOf("model")];
      spamPct[m] = spamPct[m] || { n: 0, k: 0 };
      spamPct[m].n += Number(v[c.indexOf("n")]);
      spamPct[m].k += Number(v[c.indexOf("predicted_phishing")]);
    }
  }
  card(s, 6.25, 1.2, 3.25, 3.95);
  text(s, "Hata analizi", { x: 6.45, y: 1.3, w: 2.9, h: 0.3, fontSize: 15, bold: true, fontFace: HEAD });
  const items = fnd.slice(0, 4).flatMap(([h, b], i) => [
    { text: h, options: { bold: true, breakLine: true } },
    { text: b, options: { color: MUTED, fontSize: 10.5, breakLine: true } },
  ]);
  items.push({ text: "Spam'e yanlış alarm", options: { bold: true, breakLine: true } });
  const sp = avail.filter((m) => spamPct[m.key]);
  items.push({ text: sp.length ? sp.map((m) => `${m.name.split(" ")[0]} ${pct(spamPct[m.key].k / spamPct[m.key].n)}`).join(", ") + " (3.000 spam örneği)" : "analiz bekleniyor",
    options: { color: MUTED, fontSize: 10.5 } });
  text(s, items, { x: 6.45, y: 1.68, w: 2.95, h: 3.4, fontSize: 11.5, paraSpaceAfter: 2 });
  s.addNotes(
    "Kaynaklar arası testte bir phishing kaynağını eğitimden tamamen çıkarıp sadece testte kullandık. " +
    "Sonuç: aynı dağılımdaki ≈%98 recall, kaynak değişince dramatik düşüyor. ROC-AUC'nin görece yüksek kalması, modellerin sıralamayı kısmen koruduğunu ama " +
    "doğrulama setinde seçilen eşiğin yeni kaynağa taşınamadığını gösteriyor. Bu, literatürdeki %99 skorların büyük kısmının kaynak ipucu olabileceğini destekliyor. " +
    `Modeller arasında en dayanıklısı ön-eğitimli DistilBERT: Nazario ile eğitilip Nigerian üzerinde test edildiğinde PR-AUC ${fmt("xs_train_nazario_distilbert", "pr_auc")}, TF-IDF ${fmt("xs_train_nazario_tfidf_lr", "pr_auc")}, BiLSTM ${fmt("xs_train_nazario_bilstm", "pr_auc")}. Geniş metin üzerinde ön-eğitim genellemeye yardım ediyor ama sorunu çözmüyor. ` +
    "Önemli ödünleşim: kaynak değişince en iyi genelleyen DistilBERT, genel spam e-postalarını da en çok phishing sanan model; daha geniş bir 'şüpheli e-posta' kavramı öğreniyor. " +
    "Ayrıca en emin kaçırılan phishing örneklerinin bir kısmı aslında etiket hatası (ör. Nigerian_Fraud içinde kostüm alışverişi e-postası) — veri setindeki gürültü. " +
    "Hata analizinin ayrıntısı results/error_analysis.md dosyasında: en emin yanlışlar, kaynak bazında recall ve yanlış alarm oranları, spam e-postalarına verilen yanlış alarm.");
}

// =====================================================================
// 9 — Demo
// =====================================================================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  frame(s, "5 · Demo / uygulama", "Canlı demo: Gradio arayüzü");
  if (exists("slides/assets/demo_screenshot.png")) {
    const sz = imgSize("slides/assets/demo_screenshot.png", 5.6, 3.85);
    s.addImage({ path: R("slides/assets/demo_screenshot.png"), x: 0.5, y: 1.25, w: sz.w, h: sz.h,
      shadow: { type: "outer", color: "000000", opacity: 0.18, blur: 6, offset: 2, angle: 90 } });
  } else image(s, "slides/assets/demo_screenshot.png", 0.5, 1.25, 5.6, 3.85, "Demo ekran görüntüsü eklenecek");
  const feats = [
    ["Girdi", "Konu + gövde yapıştır, örnek seç veya .eml yükle (≤ 2 MB)."],
    ["Çıktı", "Her model için olasılık, kayıtlı eşik ve PHISHING / MEŞRU kararı."],
    ["Açıklama", "BiLSTM attention vurgusu, TF-IDF'te karara en çok katkı veren 10 kelime."],
    ["Güvenlik", "HTML işlenmez, ek açılmaz, URL'ler açılmaz (hxxp://…[.]com), sadece 127.0.0.1."],
  ];
  feats.forEach(([h, b], i) => {
    const y = 1.3 + i * 0.95;
    numberDot(s, 6.4, y, i + 1);
    text(s, h, { x: 6.85, y: y - 0.02, w: 2.7, h: 0.28, fontSize: 13.5, bold: true });
    text(s, b, { x: 6.85, y: y + 0.26, w: 2.7, h: 0.62, fontSize: 10.5, color: MUTED });
  });
  s.addNotes(
    "Canlı demo akışı (yaklaşık 2-3 dakika, metinler app/demo_script.md dosyasında): 1) Örneklerden PayPal phishing'ini seç → üç model PHISHING. " +
    "2) BiLSTM attention vurgusunda 'account, limited, update' gibi kelimeleri ve TF-IDF katkılarını göster. 3) Meşru bir Enron e-postası → üç model MEŞRU. " +
    "4) Replika saat reklamı (genel spam) → üç model de MEŞRU: spam phishing değil. " +
    "5) Türkçe phishing metni → eğitimde hiç Türkçe olmamasına rağmen sadece DistilBERT yakalıyor (0,97), TF-IDF ve BiLSTM kaçırıyor: ön-eğitimin genellemeye katkısı. " +
    "Yedek: demo çalışmazsa ekran kaydı videosu.");
}

// =====================================================================
// 10 — Conclusion + how to run
// =====================================================================
(async () => {
  const s = pres.addSlide({ masterName: "DARK" });
  text(s, "5 · DEMO / UYGULAMA — SONUÇ", { x: 0.5, y: 0.3, w: 9, h: 0.3, fontSize: 11, bold: true, color: ORANGE, charSpacing: 1 });
  s.addText("Sonuç: yüksek skor ≠ genelleme", { x: 0.5, y: 0.6, w: 9, h: 0.6, fontFace: HEAD, fontSize: 28, bold: true, color: WHITE, margin: 0, isTextBox: true });
  const tk = [
    ["Veri kararı en kritik adım", "Spam'i phishing saymak ve kaynak ipuçları skorları şişiriyor; temizleme + grup bazlı bölme şart."],
    ["Aynı dağılımda ≈ %99", "Üç model de neredeyse kusursuz; bu, literatürdeki yüksek skorlarla uyumlu."],
    ["Kaynak değişince düşüş", "Yeni phishing türünde recall belirgin düşüyor. Ön-eğitimli DistilBERT en dayanıklısı ama yeterli değil; güncel ve çeşitli veri gerekli."],
  ];
  tk.forEach(([h, b], i) => {
    const y = 1.45 + i * 1.0;
    numberDot(s, 0.5, y, i + 1);
    text(s, h, { x: 0.98, y: y - 0.03, w: 5.4, h: 0.3, fontSize: 15, bold: true, color: WHITE });
    text(s, b, { x: 0.98, y: y + 0.28, w: 5.4, h: 0.6, fontSize: 11.5, color: "CADCFC" });
  });
  text(s, [{ text: "Sınırlılıklar: ", options: { bold: true, color: ORANGE } },
    { text: "sadece İngilizce, eski corpus'lar, başlık/URL itibarı yok. ", options: { color: "CADCFC" } },
    { text: "Gelecek: ", options: { bold: true, color: ORANGE } },
    { text: "güncel phishing (ör. phishing_pot), LLM üretimi e-postalar, kalibrasyon ve alan uyarlaması.", options: { color: "CADCFC" } }],
  { x: 0.5, y: 4.5, w: 6.0, h: 0.75, fontSize: 11 });
  const repo = "https://github.com/mubakli/phishing-email-detection";
  const qr = await QRCode.toDataURL(repo, { margin: 1, width: 600, color: { dark: "14213DFF", light: "FFFFFFFF" } });
  card(s, 6.95, 1.45, 2.55, 3.55, WHITE);
  s.addImage({ data: qr, x: 7.17, y: 1.6, w: 2.1, h: 2.1 });
  text(s, "github.com/mubakli/\nphishing-email-detection", { x: 7.05, y: 3.75, w: 2.35, h: 0.45, fontSize: 10, color: INK, align: "center" });
  text(s, "python app/app.py", { x: 7.05, y: 4.3, w: 2.35, h: 0.3, fontSize: 11, bold: true, color: NAVY, align: "center", fontFace: "Courier New" });
  text(s, "Kod · veri kartı · rapor · sonuçlar", { x: 7.05, y: 4.6, w: 2.35, h: 0.3, fontSize: 9.5, color: MUTED, align: "center" });
  s.addNotes(
    "Üç ana çıkarım. Birincisi veri kararı: spam'i ayırmak ve kaynak ipuçlarını temizlemek, model seçiminden daha büyük etki yapıyor. " +
    "İkincisi aynı dağılımda üç model de ≈%99. Üçüncüsü kaynak değişince performans düşüyor; bu yüzden gerçek kullanımda güncel ve çeşitli veriyle " +
    "eğitim ve kalibrasyon gerekli. Kodun tamamı, veri kartı, teknik rapor ve tüm sonuçlar GitHub'da; QR kodla erişilebilir. Sorulara hazırız.");
  const out = path.join(__dirname, "phishing_detection.pptx");
  await pres.writeFile({ fileName: out });
  // drop ZIP folder entries (cloud services sometimes refuse decks that contain them)
  try { require("child_process").execSync(`zip -dq "${out}" "*/"`); } catch (e) { /* none present */ }
  console.log("wrote slides/phishing_detection.pptx; models with results:", avail.map((m) => m.key).join(", "));
})();
