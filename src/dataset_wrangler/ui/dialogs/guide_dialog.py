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
Stata (.dta). For text and Excel files a preview shows how the file will be read; change the
separator, encoding or sheet there if it looks wrong. A full profile is generated automatically.</p>

<h3 style="color:{heading}">2 · Read the profile</h3>
<p>The <b>Profile</b> panel (right) shows rows, columns, duplicates, candidate keys, and for each column its
kind, missingness and notes (whitespace, malformed dates, constant/empty columns…). Click a row to
see that column in the table. In a wide table, <b>Ctrl+F</b> goes to a column by part of its name.</p>

<h3 style="color:{heading}">3 · Clean & reshape — Quality Tools (left)</h3>
<ul>
<li><b>Outliers</b> — IQR / Z-score / Isolation Forest → flag, remove, clip or null.</li>
<li><b>Category variants</b> — fuzzy-merge <i>New York / new york / NEW YORK</i> to one value.</li>
<li><b>Text cleaning</b> — trim, case, remove accents / punctuation / emoji / HTML / URLs / emails.</li>
<li><b>Numeric → date</b> — detect & convert Unix timestamps and Excel serial dates.</li>
<li><b>Encode</b> — label / one-hot encode, bin, normalise, standardise, rank.</li>
<li><b>Smart imputation (AI)</b> — predict a column's missing values from the others.</li>
<li><b>Free-text clustering</b> — group open-ended answers into themes.</li>
</ul>
<p><b>Click ▾ in a column heading</b> (or right-click it) to rename or delete the column, change its
type, fill blanks or sort. The <b>Transform</b> menu sorts, splits and merges columns, groups, pivots and unpivots.</p>
<p>Before a step is applied, you see <b>what will change</b>: how many rows go, how many values change
or become blank, with examples. Under <b>File → Settings</b> you can have this only for steps that
lose data.</p>
<p>The <b>filter bar</b> above the table runs SQL-style conditions, e.g. <i>age &gt; 35 AND
country = 'USA'</i>.</p>

<h3 style="color:{heading}">Questionnaires — Survey menu</h3>
<ol>
<li><b>Missing-value codes</b> — turn 99 or "no answer" into blanks. Do this first; such codes
distort every mean.</li>
<li><b>Answers to numbers</b> — "Strongly disagree … Strongly agree" → 1 … 5. Check the order.</li>
<li><b>Scale: reliability and score</b> — tick the items of a scale to see Cronbach's alpha. A
negative item–rest correlation often means that an item is worded the other way round: tick
<i>Reverse</i>. Continuing adds the reversed items and each person's score. With <i>sum</i>, a person
who skipped items gets the mean of their answers times the number of items.</li>
<li><b>Reverse-code items</b> — the same reversal on its own.</li>
</ol>

<h3 style="color:{heading}">4 · Visualise</h3>
<p>The <b>Visualization</b> tab (next to the table) builds publication-ready APA charts — histogram, box,
bar, scatter, missing-value map, correlation matrix — and exports to PNG / PDF / SVG / PGF with a
ready-to-paste <b>LaTeX</b> snippet.</p>

<h3 style="color:{heading}">5 · Document & validate</h3>
<p><b>Documentation → Generate codebook</b> builds a data dictionary / APA codebook in English or
Turkish (export to Markdown, HTML, JSON). <b>Documentation → Validation</b> shows a data-quality score and checks; the
rules can be saved and loaded again for the next data set.</p>

<h3 style="color:{heading}">6 · Reproduce everything</h3>
<p>Every step is undoable (<b>Edit</b> menu / History panel) and exportable as a runnable Polars or
pandas script, or as YAML (<b>File → Export steps</b>). When next year's data arrives, open it and
choose <b>File → Apply saved steps…</b>: all steps of the YAML file run, or none if one does not
fit.</p>

<h3 style="color:{heading}">The AI assistant</h3>
<p>The <b>AI Assistant</b> panel uses a language model on your own computer. In <b>File →
Settings</b>, choose <b>This program</b> and a model you have downloaded (for example with LM Studio,
which does not have to be open), or connect to a running server such as LM Studio or Ollama; load a
model there with a context length of 8,192 or more. The assistant <i>proposes</i> changes with
rationale and risks — nothing is applied until you click <b>Apply</b>. An answer can take half a
minute or longer; <b>Stop</b> ends the wait.</p>

<h3 style="color:{heading}">Appearance</h3>
<p>Use the <b>View</b> menu to switch <b>theme</b> (Dark / Light) and <b>font size</b>, and to
show or hide any panel.</p>
"""

_GUIDE_TR = """
<p style="color:{muted}">Araştırma veri kümelerini temizlemek ve anlamak için yerelde çalışan,
yapay zekâ destekli bir çalışma ortamı. Hiçbir veri bilgisayarınızdan çıkmaz.</p>

<h3 style="color:{heading}">1 · Veriyi yükleyin</h3>
<p><b>Dosya → Veri seti aç…</b> — CSV, TSV, Excel, Parquet, Feather, JSON/JSONL, SPSS (.sav),
Stata (.dta). Metin ve Excel dosyalarında önce dosyanın nasıl okunacağını gösteren bir önizleme
açılır; yanlış görünüyorsa ayırıcıyı, karakter kodlamasını ya da sayfayı orada değiştirin. Yüklenince
otomatik olarak tam bir profil çıkar.</p>

<h3 style="color:{heading}">2 · Profili okuyun</h3>
<p><b>Profil</b> paneli (sağda) satır ve sütun sayısını, yinelenen satırları, olası anahtarları ve her
sütunun türünü, eksik değer oranını ve uyarılarını (fazla boşluk, bozuk tarih, sabit ya da boş sütun…)
gösterir. Bir satıra tıklayınca o sütun tabloda görünür. Geniş tablolarda <b>Ctrl+F</b> ile sütunu
adının bir bölümünden bulabilirsiniz.</p>

<h3 style="color:{heading}">3 · Temizle & yeniden şekillendir — Kalite Araçları (solda)</h3>
<ul>
<li><b>Aykırı değerler</b> — IQR / Z-skor / Isolation Forest → işaretle, sil, kırp veya boşalt.</li>
<li><b>Kategori varyantları</b> — <i>New York / new york / NEW YORK</i>'u tek değere birleştir.</li>
<li><b>Metin temizleme</b> — kırp, harf durumu, aksan / noktalama / emoji / HTML / URL / e-posta kaldır.</li>
<li><b>Sayısal → tarih</b> — Unix zaman damgası ve Excel serial tarihlerini tespit et ve dönüştür.</li>
<li><b>Kodlama</b> — label / one-hot kodlama, kutulama, normalize, standardize, sıralama.</li>
<li><b>Akıllı doldurma (AI)</b> — bir sütunun eksik değerlerini diğerlerinden tahmin et.</li>
<li><b>Serbest metin kümeleme</b> — açık uçlu yanıtları temalara ayır.</li>
</ul>
<p><b>Sütun başlığındaki ▾ işaretine tıklayarak</b> (ya da başlığa sağ tıklayarak) sütunu yeniden
adlandırabilir, silebilir, tipini değiştirebilir, boşluklarını doldurabilir ya da ona göre
sıralayabilirsiniz. <b>Dönüştür</b> menüsünde sıralama, sütun bölme ve birleştirme, gruplama, satırları
sütunlara ve sütunları satırlara çevirme bulunur.</p>
<p>Bir adım uygulanmadan önce <b>neyin değişeceğini</b> görürsünüz: kaç satır silinecek, kaç değer
değişecek ya da boşalacak, örnekleriyle. <b>Dosya → Ayarlar</b> bölümünden bunun yalnızca veri kaybı
olacaksa gösterilmesini seçebilirsiniz.</p>
<p>Tablonun üstündeki <b>filtre çubuğu</b> SQL tarzı koşullar çalıştırır, ör. <i>age &gt; 35 AND
country = 'USA'</i>.</p>

<h3 style="color:{heading}">Anket verisi — Anket menüsü</h3>
<ol>
<li><b>Eksik değer kodları</b> — 99 ya da "cevap yok" gibi değerleri boş değere çevirir. Önce bunu yapın;
bu kodlar bütün ortalamaları bozar.</li>
<li><b>Yanıtları sayıya çevir</b> — "Kesinlikle katılmıyorum … Kesinlikle katılıyorum" → 1 … 5. Sırayı
kontrol edin.</li>
<li><b>Ölçek: güvenirlik ve puan</b> — bir ölçeğin maddelerini işaretleyince Cronbach alfayı görürsünüz.
Eksi madde–toplam korelasyonu çoğu zaman maddenin ters ifade edildiğini gösterir: <i>Ters</i> kutusunu
işaretleyin. Devam edince ters kodlanan maddeler ve her kişinin puanı tabloya eklenir. <i>Toplam</i>
seçiliyse, madde atlamış kişinin puanı yanıtlarının ortalaması çarpı madde sayısıdır.</li>
<li><b>Maddeleri ters kodla</b> — aynı ters çevirmeyi tek başına yapar.</li>
</ol>

<h3 style="color:{heading}">4 · Görselleştirin</h3>
<p><b>Görselleştirme</b> sekmesi (tablonun yanında) yayına hazır APA grafikleri üretir — histogram, kutu,
çubuk, dağılım, eksik-değer haritası, korelasyon matrisi — ve PNG / PDF / SVG / PGF olarak, ayrıca
yapıştırmaya hazır <b>LaTeX</b> koduyla dışa aktarır.</p>

<h3 style="color:{heading}">5 · Belgele & doğrula</h3>
<p><b>Dokümantasyon → Kod kitabı oluştur</b> Türkçe ya da İngilizce veri sözlüğü veya APA kod kitabı
hazırlar (Markdown, HTML, JSON).
<b>Dokümantasyon → Doğrulama</b> veri kalitesi skorunu ve kontrolleri gösterir; kuralları kaydedip bir
sonraki veri setinde yeniden yükleyebilirsiniz.</p>

<h3 style="color:{heading}">6 · Her şeyi tekrarlanabilir kılın</h3>
<p>Her adım geri alınabilir (<b>Düzen</b> menüsü / Geçmiş paneli) ve çalıştırılabilir bir Polars ya
da pandas betiği veya YAML olarak dışa aktarılabilir (<b>Dosya → Adımları dışa aktar</b>). Gelecek
yılın verisi geldiğinde dosyayı açıp <b>Dosya → Kayıtlı adımları uygula…</b> deyin: YAML dosyasındaki
adımların hepsi uygulanır, biri uymuyorsa hiçbiri uygulanmaz.</p>

<h3 style="color:{heading}">Yapay zekâ asistanı</h3>
<p><b>Yapay Zekâ Asistanı</b> paneli kendi bilgisayarınızdaki bir dil modelini kullanır. <b>Dosya →
Ayarlar</b> bölümünde <b>Bu uygulama</b>'yı ve indirdiğiniz bir modeli seçin (örneğin LM Studio ile
indirdiğiniz; LM Studio'nun açık olması gerekmez) ya da LM Studio, Ollama gibi çalışan bir sunucuya
bağlanın; orada modeli en az 8192 bağlam uzunluğuyla yükleyin. Asistan değişiklikleri gerekçe ve
risklerle <i>önerir</i>; siz <b>Uygula</b>'ya basana kadar hiçbir şey uygulanmaz. Yanıt yarım dakika
ya da daha uzun sürebilir; <b>Durdur</b> beklemeyi bitirir.</p>

<h3 style="color:{heading}">Görünüm</h3>
<p><b>Görünüm</b> menüsünden <b>tema</b> (Koyu / Açık) ve <b>yazı boyutu</b> değiştirebilir, panelleri
gösterip gizleyebilirsiniz.</p>
"""
