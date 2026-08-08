"""A 'How to use this app?' guide, shown from the Documentation menu.

The content adapts to the active UI language (Turkish / English) and the active theme colours, so it
stays readable in both Dark and Light mode.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QTextBrowser, QVBoxLayout

from dataset_wrangler.core.i18n import get_translator, tr
from dataset_wrangler.ui import theme


class GuideDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("guide.title"))
        self.resize(760, 680)

        layout = QVBoxLayout(self)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setHtml(self._html())
        layout.addWidget(browser)

        row = QHBoxLayout()
        row.addStretch(1)
        close = QPushButton(tr("codebook.close"))
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)

    def _html(self) -> str:
        pal = theme.current()
        lang = get_translator().language
        body = _GUIDE_TR if lang == "tr" else _GUIDE_EN
        return (
            f"<div style='font-family:Inter,\"Segoe UI\",sans-serif;color:{pal.text};"
            f"line-height:1.6;'>"
            f"<div style='font-family:Georgia,serif;font-size:22px;color:{pal.heading};'>"
            f"Hermetic<span style='color:{pal.amber};'>AI</span></div>"
            f"<div style='color:{pal.accent};font-size:12px;margin-bottom:14px;'>"
            f"{theme.ORG_NAME}</div>"
            + body.format(accent=pal.accent, heading=pal.heading, muted=pal.muted)
            + "</div>"
        )


_GUIDE_EN = """
<p style="color:{muted}">A local-first, AI-assisted workbench for cleaning and understanding
research datasets. Nothing leaves your computer.</p>

<h3 style="color:{heading}">1 · Load your data</h3>
<p><b>File → Open dataset…</b> — CSV, TSV, Excel, Parquet, Feather, JSON/JSONL, SPSS (.sav),
Stata (.dta). A full profile is generated automatically.</p>

<h3 style="color:{heading}">2 · Read the profile</h3>
<p>The <b>Profile</b> panel (right) shows rows, columns, duplicates, candidate keys, and per-column
types, missingness and quality flags (whitespace, malformed dates, constant/empty columns…).</p>

<h3 style="color:{heading}">3 · Clean & reshape — Quality Tools (left)</h3>
<ul>
<li><b>Outliers</b> — IQR / Z-score / Isolation Forest → flag, remove, clip or null.</li>
<li><b>Category variants</b> — fuzzy-merge <i>New York / new york / NEW YORK</i> to one value.</li>
<li><b>Text cleaning</b> — trim, case, remove accents / punctuation / emoji / HTML / URLs / emails.</li>
<li><b>Numeric → date</b> — detect & convert Unix timestamps and Excel serial dates.</li>
<li><b>Encode / reshape</b> — label / one-hot encode, bin, normalise, standardise, rank.</li>
<li><b>Smart imputation (AI)</b> — predict a column's missing values from the others.</li>
<li><b>Free-text clustering</b> — group open-ended answers into themes (optional [text] extra).</li>
</ul>
<p>The <b>filter bar</b> above the table runs SQL-style conditions, e.g. <i>age &gt; 35 AND
country = 'USA'</i>.</p>

<h3 style="color:{heading}">4 · Visualise</h3>
<p>The <b>Visualization</b> panel (bottom) builds publication-ready APA charts — histogram, box,
bar, scatter, missing-value map, correlation matrix — and exports to PNG / PDF / SVG / PGF with a
ready-to-paste <b>LaTeX</b> snippet.</p>

<h3 style="color:{heading}">5 · Document & validate</h3>
<p><b>Documentation → Generate codebook</b> builds a data dictionary / APA codebook (export to
Markdown, HTML, JSON). <b>Documentation → Validation</b> shows a data-quality score and checks.</p>

<h3 style="color:{heading}">6 · Reproduce everything</h3>
<p>Every step is undoable (<b>Edit</b> menu / History panel) and exportable as a runnable Polars or
pandas script, or a YAML pipeline (<b>File → Export pipeline</b>).</p>

<h3 style="color:{heading}">The AI assistant</h3>
<p>The <b>AI Assistant</b> panel connects to a local LLM (e.g. LM Studio at
<code>http://127.0.0.1:1234</code>). It <i>proposes</i> changes with rationale and risks — nothing
is applied until you click <b>Apply</b>.</p>

<h3 style="color:{heading}">Appearance</h3>
<p>Use the <b>View</b> menu to switch <b>theme</b> (Dark / Light) and <b>font size</b>, and to
show or hide any panel.</p>
"""

_GUIDE_TR = """
<p style="color:{muted}">Araştırma veri kümelerini temizlemek ve anlamak için yerelde çalışan,
yapay zekâ destekli bir çalışma ortamı. Hiçbir veri bilgisayarınızdan çıkmaz.</p>

<h3 style="color:{heading}">1 · Veriyi yükleyin</h3>
<p><b>Dosya → Veri seti aç…</b> — CSV, TSV, Excel, Parquet, Feather, JSON/JSONL, SPSS (.sav),
Stata (.dta). Yüklenince otomatik olarak tam bir profil çıkar.</p>

<h3 style="color:{heading}">2 · Profili okuyun</h3>
<p><b>Profil</b> paneli (sağda) satır/sütun sayısını, yinelenenleri, aday anahtarları ve sütun
bazında tip, eksiklik ve kalite bayraklarını (boşluk, bozuk tarih, sabit/boş sütun…) gösterir.</p>

<h3 style="color:{heading}">3 · Temizle & yeniden şekillendir — Kalite Araçları (solda)</h3>
<ul>
<li><b>Aykırı değerler</b> — IQR / Z-skor / Isolation Forest → işaretle, sil, kırp veya boşalt.</li>
<li><b>Kategori varyantları</b> — <i>New York / new york / NEW YORK</i>'u tek değere birleştir.</li>
<li><b>Metin temizleme</b> — kırp, harf durumu, aksan / noktalama / emoji / HTML / URL / e-posta kaldır.</li>
<li><b>Sayısal → tarih</b> — Unix zaman damgası ve Excel serial tarihlerini tespit et ve dönüştür.</li>
<li><b>Kodlama / reshape</b> — label / one-hot kodlama, kutulama, normalize, standardize, sıralama.</li>
<li><b>Akıllı doldurma (AI)</b> — bir sütunun eksik değerlerini diğerlerinden tahmin et.</li>
<li><b>Serbest metin kümeleme</b> — açık uçlu yanıtları temalara ayır (opsiyonel [text] eklentisi).</li>
</ul>
<p>Tablonun üstündeki <b>filtre çubuğu</b> SQL tarzı koşullar çalıştırır, ör. <i>age &gt; 35 AND
country = 'USA'</i>.</p>

<h3 style="color:{heading}">4 · Görselleştirin</h3>
<p><b>Görselleştirme</b> paneli (altta) yayına hazır APA grafikleri üretir — histogram, kutu,
çubuk, dağılım, eksik-değer haritası, korelasyon matrisi — ve PNG / PDF / SVG / PGF olarak, ayrıca
yapıştırmaya hazır <b>LaTeX</b> koduyla dışa aktarır.</p>

<h3 style="color:{heading}">5 · Belgele & doğrula</h3>
<p><b>Dokümantasyon → Codebook oluştur</b> veri sözlüğü / APA codebook üretir (Markdown, HTML, JSON).
<b>Dokümantasyon → Doğrulama</b> veri kalitesi skorunu ve kontrolleri gösterir.</p>

<h3 style="color:{heading}">6 · Her şeyi tekrarlanabilir kılın</h3>
<p>Her adım geri alınabilir (<b>Düzen</b> menüsü / Geçmiş paneli) ve çalıştırılabilir bir Polars ya
da pandas betiği veya YAML pipeline olarak dışa aktarılabilir (<b>Dosya → Pipeline dışa aktar</b>).</p>

<h3 style="color:{heading}">Yapay zekâ asistanı</h3>
<p><b>Yapay Zekâ Asistanı</b> paneli yerel bir LLM'e bağlanır (ör. LM Studio,
<code>http://127.0.0.1:1234</code>). Değişiklikleri gerekçe ve risklerle <i>önerir</i>; siz
<b>Uygula</b>'ya basana kadar hiçbir şey uygulanmaz.</p>

<h3 style="color:{heading}">Görünüm</h3>
<p><b>Görünüm</b> menüsünden <b>tema</b> (Koyu / Açık) ve <b>yazı boyutu</b> değiştirebilir, panelleri
gösterip gizleyebilirsiniz.</p>
"""
