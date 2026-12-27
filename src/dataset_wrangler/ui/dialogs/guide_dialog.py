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
<p>Drop a file on the window or choose <b>File → Open…</b>. CSV, TSV, Excel, Parquet, Feather,
JSON/JSONL, SPSS (.sav) and Stata (.dta) can be read. For text and Excel files a preview shows how the
file will be read; change the separator, encoding or sheet there if it looks wrong. No data at hand?
<b>Try it with a sample survey</b> on the first page opens a small made-up one.</p>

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
<p>A step that takes longer shows its progress under the table. <b>Cancel</b> there gives the window back
at once and leaves the data as it was.</p>

<h3 style="color:{heading}">Keep only some rows</h3>
<p><b>Choose…</b> beside the filter bar puts a condition together from lists: the column, "is", "is at
least" or "is blank", and a value. If you know SQL, write the condition into the bar yourself, e.g.
<i>age &gt; 35 AND country = 'USA'</i>; column names are completed as you type.</p>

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

<h3 style="color:{heading}">6 · Correct an earlier step</h3>
<p>The <b>History</b> panel lists every step. Select one to see what it changed. <b>Go here</b> shows the
table as it was at that point, <b>Change…</b> opens its settings, and <b>Take out</b> leaves it out. The
later steps then run again on the new result. If one of them no longer fits, you are told which one, and
nothing is changed. <b>Undo</b> takes back a correction too.</p>

<h3 style="color:{heading}">7 · Go on another day</h3>
<p><b>File → Save work</b> (Ctrl+S) writes a small <i>.hermetic</i> file with your steps, validation
rules and variable descriptions. Open it like any other file, and the table, the History and Undo are as
you left them. The data itself is not in it: keep the original data file, best in the same folder. To
pass on the cleaned table, use <b>File → Save data as…</b>.</p>

<h3 style="color:{heading}">8 · Reproduce everything</h3>
<p>All steps can be exported as a runnable Polars or pandas script, or as YAML (<b>File → Export
steps</b>). When next year's data arrives, open it and choose <b>File → Apply saved steps…</b>: all
steps of the YAML file run, or none if one does not fit.</p>

<h3 style="color:{heading}">The AI assistant</h3>
<p>The <b>AI Assistant</b> panel uses a language model on your own computer. In <b>File →
Settings</b>, choose <b>This program</b> and a model you have downloaded (for example with LM Studio,
which does not have to be open), or connect to a running server such as LM Studio or Ollama; load a
model there with a context length of 8,192 or more. The assistant <i>proposes</i> changes with
rationale and risks — nothing is applied until you click <b>Apply</b>. Proposals that build on each
other can be applied together with <b>Apply all</b>. An answer can take half a minute or longer;
<b>Stop</b> ends the wait.</p>
<p>Loaded models need several GB of memory. The status bar names them, and <b>Free memory</b> there
removes them at once; otherwise this happens after a while without use.</p>

<h3 style="color:{heading}">Appearance</h3>
<p>Use the <b>View</b> menu to switch <b>theme</b> (Dark / Light) and <b>font size</b>, and to
show or hide any panel.</p>
"""

_GUIDE_TR = """
<p style="color:{muted}">Araştırma verilerini temizlemek ve anlamak için geliştirilmiş, yapay zekâ
destekli bir çalışma ortamı. Bütün işlemler bilgisayarınızda yapılır, verileriniz dışarı çıkmaz.</p>

<h3 style="color:{heading}">1 · Veriyi yükleyin</h3>
<p>Dosyayı pencereye sürükleyin ya da <b>Dosya → Aç…</b> ile seçin. CSV, TSV, Excel, Parquet, Feather,
JSON/JSONL, SPSS (.sav) ve Stata (.dta) dosyaları açılabilir. Metin ve Excel dosyalarında önce nasıl
okunacağını gösteren bir önizleme gelir. Yanlış görünüyorsa ayırıcıyı, karakter kodlamasını ya da
sayfayı orada değiştirin. Elinizde veri yoksa ilk sayfadaki <b>Örnek bir anketle deneyin</b> düğmesi
küçük, uydurma bir anket açar.</p>

<h3 style="color:{heading}">2 · Profili okuyun</h3>
<p>Sağdaki <b>Profil</b> panelinde satır ve sütun sayısı, yinelenen satırlar ve olası anahtarlar yer alır.
Her sütunun türü, eksik değer oranı ve uyarıları da (fazla boşluk, bozuk tarih, sabit ya da boş sütun)
buradadır. Bir satıra tıklayınca o sütun tabloda görünür. Geniş tablolarda <b>Ctrl+F</b> ile sütunu
adının bir bölümünden bulabilirsiniz.</p>

<h3 style="color:{heading}">3 · Kalite araçlarıyla temizleyin</h3>
<p>Soldaki panelde şu araçlar bulunur:</p>
<ul>
<li><b>Aykırı değerler:</b> IQR, Z-skor ya da Isolation Forest ile bulunur. İşaretlenebilir, silinebilir,
kırpılabilir ya da boşaltılabilir.</li>
<li><b>Kategori varyantları:</b> <i>New York / new york / NEW YORK</i> gibi farklı yazımları tek değerde
birleştirir.</li>
<li><b>Metin temizleme:</b> Fazla boşlukları, aksanları, noktalamayı, emojileri, HTML etiketlerini,
bağlantıları ve e-posta adreslerini kaldırır, büyük ve küçük harfi düzenler.</li>
<li><b>Sayısal → tarih:</b> Sayı olarak saklanmış tarihleri (Unix zaman damgası, Excel seri tarihi) tanır
ve dönüştürür.</li>
<li><b>Kodlama:</b> Kategorileri sayıya çevirir (label, one-hot), değerleri aralıklara böler, ölçekler ve
sıralar.</li>
<li><b>Akıllı doldurma (AI):</b> Bir sütunun eksik değerlerini diğer sütunlardan tahmin eder.</li>
<li><b>Serbest metin kümeleme:</b> Açık uçlu yanıtları temalara ayırır.</li>
</ul>
<p><b>Sütun başlığındaki ▾ işaretine tıklayarak</b> (ya da başlığa sağ tıklayarak) sütunu yeniden
adlandırabilir, silebilir, tipini değiştirebilir, boşluklarını doldurabilir ya da ona göre
sıralayabilirsiniz. <b>Dönüştür</b> menüsünde sıralama, sütun bölme ve birleştirme, gruplama, satırları
sütunlara ve sütunları satırlara çevirme bulunur.</p>
<p>Bir adım uygulanmadan önce <b>neyin değişeceğini</b> görürsünüz. Kaç satırın silineceği, kaç değerin
değişeceği ya da boşalacağı örneklerle gösterilir. <b>Dosya → Ayarlar</b> bölümünden bunun yalnızca veri
kaybı olacaksa sorulmasını seçebilirsiniz.</p>
<p>Uzun süren bir adımın ilerlemesi tablonun altında görünür. Oradaki <b>Vazgeç</b> düğmesi pencereyi hemen
kullanıma açar, veri olduğu gibi kalır.</p>

<h3 style="color:{heading}">Yalnızca bazı satırlarla çalışmak</h3>
<p>Filtre çubuğunun yanındaki <b>Koşul seç…</b> düğmesiyle koşulu listelerden kurabilirsiniz. Sütunu,
karşılaştırmayı ("eşittir", "en az", "boş" gibi) ve değeri seçmeniz yeter. SQL biliyorsanız koşulu çubuğa
kendiniz de yazabilirsiniz, örneğin <i>yas &gt; 35 AND sehir = 'Ankara'</i>. Sütun adları siz yazarken
tamamlanır.</p>

<h3 style="color:{heading}">Anket verisi için neler var?</h3>
<p><b>Anket</b> menüsündeki araçları şu sırayla kullanın:</p>
<ol>
<li><b>Eksik değer kodları:</b> 99 ya da "cevap yok" gibi değerleri boş değere çevirir. Bu kodlar bütün
ortalamaları bozduğu için önce bunu yapın.</li>
<li><b>Yanıtları sayıya çevir:</b> "Kesinlikle katılmıyorum" ile "Kesinlikle katılıyorum" arasındaki
yanıtlara 1 ile 5 arasında sayılar verir. Sırayı kontrol edin.</li>
<li><b>Ölçek: güvenirlik ve puan:</b> Bir ölçeğin maddelerini işaretleyince Cronbach alfayı görürsünüz.
Eksi madde–toplam korelasyonu çoğu zaman maddenin ters ifade edildiğini gösterir. O maddede <i>Ters</i>
kutusunu işaretleyin. Devam edince ters kodlanan maddeler ve her kişinin puanı tabloya eklenir.
<i>Toplam</i> seçiliyse, madde atlamış kişinin puanı yanıtlarının ortalaması çarpı madde sayısıdır.</li>
<li><b>Maddeleri ters kodla:</b> Aynı ters çevirmeyi tek başına yapar.</li>
</ol>

<h3 style="color:{heading}">4 · Grafik hazırlayın</h3>
<p>Tablonun yanındaki <b>Görselleştirme</b> sekmesi yayına hazır APA grafikleri üretir. Histogram, kutu,
çubuk ve dağılım grafiklerinin yanı sıra eksik değer haritası ve korelasyon matrisi de çizilebilir.
Grafikler PNG, PDF, SVG ya da PGF olarak, yapıştırmaya hazır <b>LaTeX</b> koduyla birlikte
kaydedilebilir.</p>

<h3 style="color:{heading}">5 · Veriyi belgeleyin ve denetleyin</h3>
<p><b>Dokümantasyon → Kod kitabı oluştur</b> Türkçe ya da İngilizce veri sözlüğü veya APA kod kitabı
hazırlar (Markdown, HTML, JSON). <b>Dokümantasyon → Doğrulama</b> veri kalitesi puanını ve kontrolleri
gösterir. Kuralları kaydedip bir sonraki veri setinde yeniden yükleyebilirsiniz.</p>

<h3 style="color:{heading}">6 · Eski bir adımı düzeltmek</h3>
<p><b>Geçmiş</b> panelinde bütün adımlar sıralanır. Birini seçince neyi değiştirdiği yazılır. <b>Buraya
dön</b> tablonun o andaki hâlini gösterir, <b>Değiştir…</b> adımın ayarlarını açar, <b>Çıkar</b> ise adımı
aradan alır. Sonraki adımlar yeni sonuç üzerinde yeniden uygulanır. Biri artık uymuyorsa hangisi olduğunu
görürsünüz ve hiçbir şey değişmez. <b>Geri al</b> yaptığınız düzeltmeyi de geri alır.</p>

<h3 style="color:{heading}">7 · Ertesi gün kaldığınız yerden sürdürün</h3>
<p><b>Dosya → Çalışmayı kaydet</b> (Ctrl+S) adımlarınızı, doğrulama kurallarınızı ve değişken
açıklamalarınızı küçük bir <i>.hermetic</i> dosyasına yazar. Bu dosyayı diğerleri gibi açtığınızda tablo,
geçmiş ve geri alma bıraktığınız gibi gelir. Verinin kendisi bu dosyada bulunmaz. Özgün veri dosyasını
saklayın, en iyisi ikisini aynı klasörde tutmaktır. Temizlenmiş tabloyu başkasına vermek için <b>Dosya →
Veriyi farklı kaydet…</b> seçeneğini kullanın.</p>

<h3 style="color:{heading}">8 · Aynı adımları yeni veride kullanın</h3>
<p>Adımların tümü çalıştırılabilir bir Polars ya da pandas betiği veya YAML olarak dışa aktarılabilir
(<b>Dosya → Adımları dışa aktar</b>). Gelecek yılın verisi geldiğinde dosyayı açıp <b>Dosya → Kayıtlı
adımları uygula…</b> deyin. YAML dosyasındaki adımların hepsi uygulanır, biri uymuyorsa hiçbiri
uygulanmaz.</p>

<h3 style="color:{heading}">Yapay zekâ asistanı</h3>
<p><b>Yapay Zekâ Asistanı</b> paneli kendi bilgisayarınızdaki bir dil modelini kullanır. <b>Dosya →
Ayarlar</b> bölümünde <b>Bu uygulama</b> seçeneğini ve indirdiğiniz bir modeli seçin. Modeli LM Studio ile
indirdiyseniz LM Studio'nun açık olması gerekmez. Dilerseniz LM Studio ya da Ollama gibi çalışan bir
sunucuya da bağlanabilirsiniz. O durumda modeli en az 8192 bağlam uzunluğuyla yükleyin.</p>
<p>Asistan değişiklikleri gerekçesi ve riskleriyle <i>önerir</i>. Siz <b>Uygula</b> düğmesine basana kadar
hiçbir şey değişmez. Birbirini izleyen önerileri <b>Hepsini uygula</b> ile tek seferde uygulayabilirsiniz.
Yanıt yarım dakika ya da daha uzun sürebilir. <b>Durdur</b> beklemeyi bitirir.</p>
<p>Yüklü modeller birkaç GB bellek kullanır. Adları durum çubuğunda yazar, yanındaki <b>Belleği boşalt</b>
düğmesi onları hemen bellekten çıkarır. Bir süre kullanılmayan modeller kendiliğinden çıkarılır.</p>

<h3 style="color:{heading}">Görünüm</h3>
<p><b>Görünüm</b> menüsünden <b>temayı</b> (Koyu / Açık) ve <b>yazı boyutunu</b> değiştirebilir, panelleri
gösterip gizleyebilirsiniz.</p>
"""
