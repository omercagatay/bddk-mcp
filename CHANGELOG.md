# Değişiklik Günlüğü

Bu dosya BDDK MCP projesindeki önemli değişiklikleri Türkçe olarak kaydeder.
Biçim, [Keep a Changelog](https://keepachangelog.com/tr-TR/1.1.0/) yaklaşımına
yakındır; ancak repository'nin tarihsel sürümleme düzensizliklerini gizlemez.
Sürüm numaraları [Anlamsal Sürümleme](https://semver.org/lang/tr/) ilkeleriyle
yorumlanmalıdır.

## Sürümleme hakkında önemli not

Uygulama/paket sürümü, `v0001`–`v0011` adlı eski PostgreSQL migration
sürümlerinden bağımsızdır. PostgreSQL backend'i ve migration'ları 2026-11-10'da
kaldırıldı (Git etiketi `archive/postgres-2026-11-10`); güncel corpus sözleşmesi
`meta` tablosundaki `SCHEMA_VERSION = 2` değeridir (2026-11-15'e kadar 1) ve migration kaydı yoktur. Sürüm geçmişi:

- `1.0.0` ve `2.0.0`, Git'te gerçekten `v1.0.0` ve `v2.0.0` etiketiyle
  işaretlenmiş tek sürümlerdir. `v1.0.0` etiketindeki `pyproject.toml` paket
  metadata'sı hâlâ `0.1.0` olduğundan ilk etikette de sürüm kaynağı tam uyumlu
  değildir; `v2.0.0` noktasında paket metadata'sı `2.0.0` olur.
- `3.0.0` ve `4.0.0`, `pyproject.toml` içindeki paket sürümünü değiştiren
  commit dönemleridir; bunlara karşılık gelen Git etiketi yoktur.
- Commit mesajlarında geçen “v5” SQLite/FTS5 özelliğini, “v6” ise ChromaDB
  özelliğini adlandırır. Bu iki commit sırasında paket sürümü hâlâ `4.0.0` idi;
  dolayısıyla bunlar resmî `5.0.0` veya `6.0.0` sürümleri değildir.
- Gerçek paket `5.0.0`, 9 Nisan 2026 tarihli PostgreSQL/pgvector ağırlıklı
  refactor ile başladı; bu sürüm için de Git etiketi oluşturulmadı.
- Mevcut geliştirme dalı paket metadata'sını `5.0.1` olarak taşır, ancak henüz
  yayımlanmış veya etiketlenmiş bir release değildir.
- `v0001`–`v0011` adları Python paket sürümü değil, ileri yönlü PostgreSQL
  migration sürümleridir. Bir uygulama release'i birden fazla migration
  içerebilirdi; bu migration'lar artık kodda yoktur, yalnızca Git geçmişindedir.

## [Yayınlanmadı] — hedef paket sürümü 5.0.1

### Değişti — yönerge dosyaları: test kapsamı, delegasyon ve eksik yollar (2027-01-01)

Yalnızca `AGENTS.md` ve `CLAUDE.md`; kod, araç yüzeyi, corpus ve seed değişmedi.

- Test: önce değişen şeyin testleri, sonda bir kez tüm suite; geçen suite değişmemiş
  kodda yeniden çalıştırılmaz. Retrieval, sıralama, bölüm ayrıştırıcı, embedding,
  corpus build, güvenlik sınırları ve zor tekrarlanan hatalarda kontrol riske göre yapılır.
- Kapsam: işin dışında fark edilenler yapılmaz, raporun sonunda listelenir.
- Delegasyon: birkaç araç çağrılık iş doğrudan yapılır. Orchestrator en güçlü subagent
  modelinde çalışıyorsa yargı gerektiren işi kendisi yapar; en üst modelde çalışıyorsa eski
  kural sürer. En üst modelle bağımsız ikinci inceleme değişmedi.
- Başka bir ajanın, danışmanın veya botun itirazı doğrulanacak bir iddiadır, emir değildir;
  sahibin onayları ve açık güvenlik bulgusu kuralı bundan etkilenmez.
- `CLAUDE.md`: belge onarımında reddedilen bölgelerin ve tabloların sayfa görüntüsüyle
  karşılaştırılması en güçlü subagent modeline verilir.
- Düzeltme: `AGENTS.md`, `CLAUDE.md`'deki "Owner's mandate" bölümünü de anıyor; `bddk_mcp/`
  öneki eksik olan dosya yolları tamamlandı.

### Eklendi — doğrulama döngüleri, arama değerlendirme kapısı ve yönerge dosyaları (2026-11-17)

Servisin davranışı ve corpus değişmedi; değişen, bir değişikliğin nasıl
doğrulandığı ve ajanların hangi kurallarla çalıştığı.

Arama değerlendirmesi artık depoda ve geçti/kaldı sonucu veriyor:

- `tests/fixtures/section_search_audit.json`: 78 denetim sorusu (71'i cevaplanabilir)
  ve beklenen hükümleri. Soruları ve cevapları bakımcının ajanları 2026-11-14'te
  corpus'taki kamuya açık metinlerden yazdı; hiçbir müfettiş yazmadı ya da
  incelemedi, bir cevap (A03) tartışmalı olarak işaretli.
- Her test çalıştırmasında (`tests/test_section_search_audit.py`): semantic slot
  olmadan 71 sorunun 55'i bulunur; kaçırıldığı kayıtlı 16 soru strict xfail'dir,
  yani bir sorunun kaybedilmesi de fark edilmeden kazanılması da testi kırar.
- Gerçek modelle (`scripts/eval_section_search.py --corpus PATH` ve CI'da
  `image-smoke`): 71 sorunun 60'ı; kayıttan sapan her soru yazılır ve çıkış kodu 1
  olur. Kayıt, 2026-11-16 ölçümüyle soru soru aynıdır.
- Sınır: iki kapı da yalnızca bu 71 sorudaki sonuçların değişmediğini kanıtlar;
  başka sorular, cevabın hukuken doğruluğu ya da metnin güncelliği hakkında bir şey
  söylemez. Kayıt Windows'ta ölçüldü; Linux'taki ilk çalışma bu PR'ın CI'ıdır.

Yerel doğrulama döngüleri çalışır hâle geldi:

- `.claude/settings.json` hook'ları `jq` kurulu olmadığı için hiç çalışmıyordu.
  Commit kapısı artık Bash ve PowerShell'de `if` filtresiyle çalışır (ruff check ve
  format --check; `cd … && git commit` de yakalanır). Düzenleme sonrası hook
  (`.claude/hooks/ruff_after_edit.py`) dosyayı düzeltmez, bulguyu bildirir.
- İzin listesi: test, lint, format kontrolü, hygiene ve kilit kontrolü sorulmadan
  çalışır. `Bash(railway *)` girdisi salt okunur komutlara daraltıldı; shell'den
  deploy, `railway run` ve yapılandırma uygulama artık her seferinde sorar
  (`mcp__railway` girdisi değişmedi: Railway MCP sunucusu bağlıysa araçları hâlâ
  sorulmadan çalışır; sahibin kararına bırakıldı). `pytest` için
  `--basetemp` ve `--pastebin` reddedilir; ruff yalnızca dosya değiştirmeyen
  biçimiyle izinlidir.
- pytest: `--strict-markers`, strict xfail, asyncio fixture loop scope. Loopback
  dışına bağlanan ya da yerel olmayan bir adı çözen birim testi artık kırılır
  (`tests/conftest.py`, Windows proactor yolu dahil); gerçek tokenizer'ı yükleyen
  tek test `network` ile işaretli.
- CI: `main`'e yapılan her push kendi concurrency grubunda çalışır; sonraki merge
  onu iptal etmez ve bekleyen çalışmanın yerine geçmez (Railway, check suite'i
  iptal edilen commit'in deploy'unu atlıyordu).

Yönerge dosyaları (`/doctor prompt-audit`, hedef: oturumun modeli):

- `AGENTS.md`: modül haritası `docs/REPOSITORY_STRUCTURE.md`'ye bırakıldı (buradaki
  kopya kaymıştı: CLI listesinde `check-updates` yoktu); yeniden derleme kuralları
  madde madde yazıldı; tarihli anlatım çıkarıldı, kurallar, gerekçeler ve Git
  etiketleri kaldı; graphify komutları `CONTRIBUTING.md`'ye taşındı, kuralları
  burada kaldı.
- Sahibin kararları kurallara yazıldı. Yalnızca depoyu bakan Claude Code ajanı için
  (`CLAUDE.md`, "Owner's mandate"; `AGENTS.md`'deki genel kurallar diğer ajanlar
  için aynen duruyor): neyin yapılacağına ve "bitti"nin ne olduğuna sahip karar verir;
  müfettişin gördüğünü değiştiren her şey (sıralama, uyarı metinleri, araç çıktıları, corpus
  içeriği) buna dahildir ve uygulanmadan önce sahibe sunulur. Nasıl yapılacağı (kod
  yapısı, testler, araçlar, CI) ve yerel dallardaki commit'ler ajanda;
  `git push`, merge, deploy, corpus ve `seed_data/` değişikliği, şema değişikliği ve
  yıkıcı işlemler için açık onay şart ve bir onay sonrakine taşınmaz. Tek istisna
  `dependabot[bot]` PR'larının merge'i: yalnızca sürüm sabitlemelerini değiştiren ve her
  commit'i Dependabot'a ait PR'lar; embedding paketlerindeki her değişiklik, ana
  sürüm atlamaları ve denetim setinde değişen bir sonuç "önce sor" listesinde. Bu
  yetki alt ajanlara geçmez. Kaynak eklemek, outbound allowlist'i genişletmek ve
  kaldırılmış bir bileşeni geri getirmek tasarım kararı sayılmaz, sahibin kararıdır.
  En üst model katmanı, müfettişin dayanabileceği işlerin bağımsız ikinci incelemesi
  için kullanılabilir, aynı anda bir ajan.
- `CLAUDE.md`: önce `@AGENTS.md`, altında Claude Code'a özel kurallar; danışman
  model adıyla değil, sahibin ayarıyla tanımlanır.
- Bu değişiklik birleştirilmeden önce en üst modelde bağımsız incelendi; inceleme
  yeniden yazımda anlamı değişen iki kuralı (snapshot değişikliğinin `build`
  tarafından fark edilmediği; onarım aracında `BDDK_REPAIR_GPU_HOST`), fazla geniş
  izin girdilerini ve hook'un denetlemesi gereken bir dosyayı çalıştırabildiğini
  buldu; hepsi düzeltildi.

### Değişti — durum belgesi: olgunluk değerlendirmesi ve eskimiş rakamlar (2026-11-17)

Yalnızca belge; kod, seed ve servis davranışı değişmedi.

- `docs/STATUS.md` yeni bir "Maturity assessment (2026-11-17)" bölümü taşıyor:
  "mühendislik betası" etiketi geçerli, ama iki yüzü aynı düzeyde değil. Kod, test
  ve güvenlik varsayılanları sürüm adayı düzeyinde; tasarım kararlılığı, bağımsız
  ölçüm, gerçek kullanım ve banka kabulü tarafı pilot düzeyinde ya da başlanmamış.
  Bölüm bunun bakımcının kendi yargısı olduğunu, bağımsız bir inceleme olmadığını
  ve etiketi neyin değiştireceğini (etiketli 5.0.1 ve değişikliksiz bir dönem,
  müfettişin yazdığı değerlendirme seti, kayıtlı gerçek kullanım, canlı uçta kimlik
  doğrulama) yazıyor.
- Formül tanımayan yöntemle çıkarılmış belge sayısı düzeltildi: 297 değil, 332
  belgenin 308'i (`is_formula_aware` ile `seed_data/documents.json` üzerinde
  sayıldı). 297 rakamı 2026-11-15'te eklenen on üç belgeden önceye aitti.
- Başlıktaki doğrulama tarihi ve CI satırındaki test sayısı güncellendi.

### Kaldırıldı — `railway.toml`; Railway geçişi tamamlandı (2026-11-17)

`.railway/railway.ts` 2026-11-17'de sabitlenmiş bir plandan `railway config apply`
ile canlı servise uygulandı (0 eklenen, 2 değişen, 0 silinen). Uygulama bir
deployment başlattı; deployment başarılı oldu ve `/health/ready` 200 döndü. Ortam
yapılandırması artık healthcheck yolunu (`/health/ready`), süresini (300 sn),
yeniden deneme sınırını (3) ve builder'ı (`DOCKERFILE`) taşıyor; bu yüzden
`railway.toml` kaldırıldı.

- `.railway/railway.ts` Railway'in sakladığı değerlerle hizalandı: builder
  `"DOCKERFILE"` (küçük harfli yazım uygulanıyordu ama her planda fark olarak
  görünüyordu) ve `restartPolicyType` satırı çıkarıldı (ON_FAILURE Railway'in
  belgelenmiş varsayılanıdır, ortam bunu saklamaz; servis ayarı ON_FAILURE
  gösterir). Bu iki düzeltmeyle `railway config plan` "already up to date" diyor.
- `railway.toml` hygiene allowlist'inden ve belgelerden çıkarıldı.
- Düzeltme: bir önceki girdi "taşıma yapılmazsa ilk deploy Dockerfile'ı kullanmaz"
  diyordu; bu yanlıştı. Railway'in belgesi kökte `Dockerfile` bulduğunda her zaman
  onunla derlediğini söylüyor. Taşıma yapılmasaydı kaybolacak olan healthcheck
  (yol ve süre) ile 3 denemelik sınırdı (belgelenmiş varsayılan 10).
- Gözlenen tutarsızlık: uygulamadan sonra ortam yapılandırması builder'ı
  `DOCKERFILE` gösterirken `serviceInstance.builder` alanı `RAILPACK` göstermeye
  devam ediyor. Belgeye göre kökteki `Dockerfile` her iki durumda da kullanılır.
- Doğrulanmayan: `railway.toml` olmadan yapılan ilk deployment bu değişikliğin
  merge'iyle gerçekleşir. Geçme ölçütü: deployment kaydında yapılandırma dosyası
  yok, builder `DOCKERFILE`, derleme logunda corpus adımı (332 belge, 12.837 chunk),
  healthcheck `/health/ready`.

### Eklendi — Railway yapılandırması Infrastructure as Code olarak (2026-11-17)

Railway, `railway.toml` (Config as Code) dosyasını 2026-12-01'de okumayı
bırakıyor. Servisin kendi ayarlarında builder Railpack ve healthcheck boş; Dockerfile
ile derleme, `/health/ready` healthcheck'i (300 sn) ve yeniden başlatma politikası
(ON_FAILURE, 3 deneme) bugün yalnızca bu dosyadan geliyor. (Bu girdinin ilk hâli
"taşıma yapılmazsa ilk deploy Dockerfile'ı kullanmaz" diyordu; yanlıştı, üstteki
girdideki düzeltmeye bakın: kaybolacak olan healthcheck ve deneme sınırıydı.)

- `.railway/railway.ts` aynı dört ayarı tanımlar; kaynak (`main`, CI check suite
  beklenir), bölge/replica ve `mcp.bankreg.app` domain'i mevcut hâliyle yazılıdır.
  Variable'lar dosya tarafından yönetilmez (`variables: { managed: false }`) ve
  kaynağa girmez.
- `.railway/package.json` ve `package-lock.json`: dosyanın yazım bağımlılığı olan
  `railway` npm paketi (3.17.0, sabit). Python paketine ve imaja girmez
  (`.dockerignore` allowlist'i `.railway/`'i almaz); `node_modules` git'e girmez.
- Bu değişiklik canlı servise hiçbir şey uygulamaz. `railway config plan` (salt
  okunur) 2026-11-17'de şunu gösterdi: 0 eklenecek, 2 değişecek, 0 silinecek
  (builder; healthcheck yolu ve süresi ile yeniden başlatma politikası).
  `railway config apply`, ardından doğrulama ve `railway.toml`'un kaldırılması
  ayrı, sahibin onayına bağlı adımlardır; `railway.toml` o zamana kadar durur.

### Eklendi — hygiene kontrolü yarım kalmış merge'i yakalar (2026-11-16)

`scripts/check_repository_hygiene.py` artık izlenen metin dosyalarında Git çakışma
işaretiyle başlayan satırı hata sayar. 2026-11-16'da bir dalın çakışması çözülürken
işaretler `CHANGELOG.md` ve `docs/STATUS.md` içinde kalmış, testler ve hygiene
kontrolü geçmişti; commit'ten önce elle fark edildi. Kontrol CI'ın lint işinde
çalışır.

### Eklendi — belgeyi PDF'inden onaran maintainer aracı repository'de (2026-11-16)

16, 1340, 1336 ve 1341'i 2026-11-15'te insan adımı olmadan PDF'lerinden onaran
prototip, version control dışındaki bir klasörden `scripts/document_repair/`
paketine taşındı: `uv run --group repair python -m scripts.document_repair PDF OUTDIR`.
Araç yalnız kendi çıktı klasörüne yazar (`repaired.md`, review listesi olan
`regions.json`, `counts.json`, `guards.json`, maskeli sayfa görüntüleri); corpus
dosyasını ve seed'i açmaz. Onaylanan metin yine `scripts/patch_doc.py` ile saklanır.

- Metin aşaması sync yolunun okuduğu metin katmanıdır (`pdftotext -layout`, seed
  convention'ı); küçük ve yükseltilmiş ya da alçaltılmış glyph'ler `$^{..}$` /
  `$_{..}$` olarak işaretlenir, dipnotlar gövdenin sonuna taşınır, Cambria Math
  glyph'leri outline'larından geri kazanılır. Formül ve çizgili tablo bölgeleri
  bulunur; her bölgenin tanınmış metni guard G0–G8 ile o bölgenin kendi metin
  katmanına karşı denetlenir.
- Varsayılan policy `recommended`: formül G0, G1, G2, G3, G5 ve G6 geçerse kabul
  edilir; tablo hiçbir zaman otomatik kabul edilmez. Bir bölge yalnız satırları
  çevresindeki metinden ayrılabiliyorsa ve 1,5 satır içindeki komşuları da
  yerine konuyorsa birleştirilir. Reddedilen her bölge ve her tablo, sayfa
  görüntüsüne karşı bir agent tarafından review edilir ve review kaydedilir.
- 2026-11-15 ölçümü (101 bölge sayfa görüntüsüne karşı okundu): bu policy ile
  kabul edilen 68 formülün 68'i doğruydu; temel guard'ları geçen 25 tablonun
  biri yanlıştı (birleşik bir hücre bölünmüş), bu yüzden her tablo review'a
  gider. Sınırlar: iki belge, tek üretici; guard'lar yer değiştirmiş kesir
  argümanlarını ve indisleri göremez; düzyazı için model kullanılmaz.
- GPU adımı isteğe bağlı ve açıktır. GPU host verilmezse (`--gpu-host` ya da
  `BDDK_REPAIR_GPU_HOST`, bir ssh alias'ı) araç hiçbir yere bir şey göndermez,
  model çağırmaz ve her bölgeyi review için listeler. Verilirse yalnız bu
  belgenin bu çalıştırmada üretilen maskeli sayfa görüntüleri ssh ile o host'a
  gider ve yalnız beklenen çıktı dosyaları geri açılır; her uzak kelime
  doğrulanır ve quote edilir. Yalnız bu çalıştırmanın tanıma çıktıları sayılır:
  yeniden kullanılan bir çıktı klasöründe kalan eskiler okunmaz. Host, HTTP outbound allowlist'ine eklenmedi (yol
  ssh'tır). GPU host'ta çalışan `recognize.py` modeli `trust_remote_code=False`
  ile yükler, greedy decode eder ve end-of-sequence'a ulaşmayan çıktıyı
  truncated sayar (G0 reddeder); meta kaydı olmayan çıktı da truncated sayılır.
- Cambria Math fontu dağıtılamaz: yolu `--math-font` ya da
  `BDDK_REPAIR_MATH_FONT`, Windows'ta varsayılanı `%WINDIR%\Fonts\cambria.ttc`.
  Font yoksa araç bunu söyler, eşlenmemiş glyph'ler `(cid:n)` kalır ve onları
  içeren bölgeyi G0 reddeder (1336'da 92 formül bölgesinin 90'ı).
- Yeni isteğe bağlı `repair` dependency group'u (pdfminer.six, pdfplumber,
  pillow, pypdfium2) yeni paket eklemez; dördü de `markitdown[pdf]` ile zaten
  lock'taydı. Serving image'ı ve CI'ın varsayılan kurulumu değişmedi.
- Regresyon: repository sürümü, önbellekteki model çıktılarıyla dört PDF'te
  prototipin `repaired.md`, `regions.json`, `guards.json`,
  `regions_detected.json` dosyalarını ve maskeli görüntülerini byte byte
  yeniden üretti; `counts.json` yalnız `total_seconds`'ta farklı. GPU adımı
  repository sürümünden çalıştırılmadı; ssh komutları sahte bir ssh ile test
  edildi.

### Değişti — bölüm araması: tanım ve formül soruları, "asgari ne kadar", çekim ekleri (2026-11-16)

`search_document_sections` 71 cevaplanabilir denetim sorusunun 18'inde hükmü ilk
ona getirmiyordu; bunlardan 7'si düzeldi (53/71'den 60/71'e). Corpus, şema, chunk,
bölüm ayrıştırıcısı, `search_document_store` sıralaması ve katalog araması
değişmedi; yeni tool ya da tool argümanı yok.

**Müfettişin fark edeceği şeyler.**

- Tanım isteyen soru ("tanım"/"tanımı", "demektir") ve formül isteyen soru
  ("formül"/"formülü") önce terimi tanımlayan bölümleri listeler: başlığı terimin
  kendisi olan madde ("Risk grubu", "Donuk alacaklar") ya da terimi satır başında
  veya liste işaretinden sonra iki noktayla yazan bölüm ("a) Nitelikli pay: ...",
  "Sermaye koruma tamponu (SKT): ..."). Kanun'un tanımı önce gelir (normlar
  hiyerarşisi), TASLAK/MÜLGA belgedeki tanım öne alınmaz. Bu sonuçlar
  `definition_match` ile ve bir "Match: DEFINITION" satırıyla işaretlenir; not,
  sıralamanın orada rank sırasında olmadığını söyler. "nitelikli pay tanımı nedir"
  Bankacılık Kanunu madde 3'ü 40. sıradan 1. sıraya, "sermaye yeterliliği standart
  oranı formülü" formülü yazan tanımlar maddesini (madde 3) ilk sıraya aldı.
- Soruda soru kelimesinin hemen önündeki "asgari"/"azami" ("asgari ne kadar",
  "asgari yüzde kaç", "azami kaç") artık zorunlu kelime değil: hüküm sınırı "en
  az", "... den az olamaz" ya da "aşamaz" diye yazar. Başka yerde terimin adıdır
  ve zorunlu kalır ("asgari ödeme tutarı nedir", "azami vade kaç ay").
- "formül"/"formülü" hiçbir zaman zorunlu kelime değil ("tanım" gibi): hüküm
  formülü hesaplamanın kendisi olarak yazar ("... bölünmesi suretiyle hesaplanır").
  Not, atlanan kelimeyi ve nedenini söyler.
- Bölüm aramasının çekime dayanıklı geçişi çoğul bulunma ekini ("kredilerde" →
  "kredi"*) ve "-ınca/-ince" ulacını ("gecikince" → "gecik"*, "geciken"i bulur)
  da atar; `search_document_store`'un keyword geçişi eski eklerle kalır.

**Ayrıntılar.**

- Düzelen sorular: N01 (yok → 1), N04 (yok → 2), D04 (yok → 1), D06 (yok → 7),
  F02 (yok → 10), F06 (yok → 1). Ayrıca D03 4 → 1, D08 4 → 2, J05 2 → 1.
- Tanım adayları tek bir FTS sorgusuyla okunur; `DocumentStore.search_document_sections`
  yeni `defining` ön süzgecini alır (terimin son kelimesi iki noktadan ya da açılan
  parantezden hemen önce, ya da ilk kelimesiyle başlayan başlık; `content_norm` ve
  `heading_norm` üzerinde LIKE), en çok 1000 aday. İlk sürüm ilk 200 kelime
  eşleşmesini okuyordu ve "banka ne demektir"de Bankacılık Kanunu'nun "Banka:"
  tanımını kaçırıyordu.
- Tanım kuralının ilk sürümü, sorular başka biçimde sorulunca birincil hükmü
  aşağı itiyordu ("risk grubu tanımı" Bankacılık Kanunu madde 49'u 7'den 10'a,
  "donuk alacak tanımı" madde 5'i 8'den 9'a); başlık biçimi ve parantezli kısaltma
  eklenince bu üç soru birincil hükmü ilk sıraya aldı.
- Madde atfının hemen arkasında yazılan fıkra ("madde 12 üçüncü fıkra", "12 nci
  maddenin 3 üncü fıkrası", "madde 12 fıkra 4") artık atfın parçası okunur; belge
  adını ya da içerik kelimesini bozmaz. Maddenin tamamı döner ve not hangi fıkranın
  okunacağını söyler. "Bankaların Kredi İşlemlerine İlişkin Yönetmelik madde 12
  üçüncü fıkra" artık madde 12'yi 1. sırada veriyor. Maliyeti (bakımcının kararıyla
  kabul edildi): bölüm cümle taramasında 900 numaralı belgenin "... Hakkında
  Yönetmeliğin (Yönetmelik) 7 inci maddesinin birinci fıkrasında;" cümlesi artık
  atıf yapılan yönetmeliğin madde 7'sine kapsanıyor ve kaynak belge ilk ondan
  düşüyor (3 → yok). Aynı cümle fıkra kelimeleri olmadan önceden de böyle
  okunuyordu; kural mevcut davranışı tutarlı hâle getiriyor. Ajan bu kuralı kabul
  ölçütü yüzünden geri almıştı (commit 47e38da); bakımcı geri ekledi.
- Denenen ve alınmayanlar: (1) Sorudaki her "asgari"/"azami"yi bırakmak
  (denendi): "asgari ödeme tutarı nedir" Banka Kartları Yönetmeliği madde 24'ü 1.
  sıradan 4.'ye indiriyor, "tüketici kredilerinde azami vade kaç ay" Kredi İşlemleri
  Yönetmeliği madde 12'yi listeden düşürüyordu. Aşağıdakiler yalnız incelendi,
  kurulmadı ve ölçülmedi: (2) corpus'ta hiç geçmeyen kelimeleri zorunlu saymamak:
  konusu corpus'ta olmayan sorulardan MASAK, 12999 ve 11250'yi atıp yanıltıcı kelime
  eşleşmeleri üretirdi. (3) Semantik yerin dolu listede de son kelime eşleşmesinin
  yerini alması: B05, C01, C06, T05 ve T06'nın hükmü 10. sırada. (4)
  `search_document_store`'un kısaltma glossary'sini bölüm aramasında kullanmak: tek
  adayı J01'di ve J01'in hükmü "asgari" kelimesini taşımıyor (soru dışında zorunlu).
  (5) Madde numarası olmadan belge adıyla kapsam ("Bankacılık Kanununa göre kredi"):
  cümle taramasında başka belgeyi adlandıran cümleler ("... Yönetmeliğe göre", "...
  Hakkında Yönetmelik çerçevesinde") kendi belgelerinden uzaklaşırdı.

**Ölçüm** (332 belgelik corpus, gerçek embedding modeli, 78 denetim sorusu, her
belgenin kendi başlığı, 267 cümle): bölüm aramasında hüküm hit@1 29'dan 35'e, hit@3
37'den 44'e, hit@10 53'ten 60/71'e; belge hit@10 63'ten 65/71'e. `search_document_store`
(belge hit@1 52, hit@10 68; hüküm hit@10 40), kendi başlığıyla 1. sıra (331/332),
store cümle taraması ve 24 sağlamlık girdisi (0 sorun) değişmedi; bölüm cümle taramasında yalnızca yukarıdaki 900 cümlesi değişti; hiçbir soru dört
ölçünün hiçbirinde kötüleşmedi. Konusu corpus'ta olmayan 7 sorunun sonuçları
birebir aynı. Süre: 78 sorunun bölüm araması süresi ölçüm gürültüsünün içinde kaldı
(aynı makinede dönüşümlü üç koşu: origin/main ortanca 189–192 ms, bu dal 158–188 ms).
Tanım ya da formül isteyen sorgu bir FTS sorgusu ekler: belirli terimlerde 10–35 ms
("nitelikli pay tanımı nedir" 14 → 34 ms, "risk grubu tanımı" 20 → 53 ms), çok
yaygın tek kelimelik terimlerde 80–125 ms ("banka ne demektir" 40 → 163 ms, "kredi
tanımı" 37 → 139 ms, "kurum tanımı" 32 → 126 ms; ön süzgeç her FTS eşleşmesinin
metninde LIKE çalıştırır).

**Yükseltme notu.** Yeniden derleme gerekmez. MCP sözleşmesi yalnızca eklemedir:
`SectionItem.definition_match`; `query_words_not_searched` ve tool açıklaması yeni
kelimeleri anlatır.

### Eklendi — kaynak fingerprint'i ve `check-updates --deep` (2026-11-15)

`check-updates` iki değişikliği göremiyordu: aynı boyutta başka bir dosyayla
değiştirilmiş bir BDDK belgesini ve metne yeni tarih getirmeyen bir mevzuat.gov.tr
değişikliğini (bir düzeltme, metnin zaten andığı bir tarihteki ikinci değişiklik).
Corpus artık her belge için kaynağın bir fingerprint'ini saklıyor ve derin kontrol
bu iki durumu da görüyor.

- Schema sürümü 2: `documents` tablosuna `source_fingerprint`
  (`<şema>:<SHA-256>`, kayıt yoksa boş) ve `source_fingerprint_at` (kaydedildiği
  Unix zamanı) eklendi. `build` ve `export` bu iki alanı `seed_data/documents.json`
  ile taşır, `scripts/patch_doc.py` onları `file_size` gibi korur; serving ve
  readiness bu alanları okumaz.
- İki fingerprint türü var. BDDK dosyasında indirilen baytların SHA-256'sı
  (`file-sha256`). mevzuat.gov.tr metninde resmî konsolide metin sayfasının
  (`MevzuatFihristDetayIframe`) normalize edilmiş görünür metninin SHA-256'sı
  (`mevzuat-text-v1`): metin yalnız baytlardan çözülür (HTTP charset kullanılmaz),
  script, style, noscript ve template öğeleri ile sync'in eklediği ek bloğu
  çıkarılır, her boşluk dizisi tek boşluğa iner. İşaretleme, öznitelik, bağlantı ve
  görsel hesaba girmez; yalnız görünen metnin değişmesi fingerprint'i değiştirir.
- `sync`, `sync --doc-id` ve `sync --add` indirdiklerinin fingerprint'ini indirme
  zamanıyla kaydeder. iframe dışındaki bir katmandan (PDF, `.htm`, Word) gelen
  mevzuat metni başka bir kaynak olduğu için fingerprint almaz; önbellekteki
  PDF'ten yeniden çıkarma hiçbir şey indirmediği için saklı fingerprint'i ve
  tarihini korur.
- `bddk-mcp check-updates --deep` her BDDK dosyasını indirir (en fazla 128 MB,
  yanıt sync'teki gibi sınıflandırılır; bir HTML hata sayfası değişiklik değil,
  hatadır) ve resmî mevzuat metnini fingerprint ile karşılaştırır. Tarih sinyali
  derin modda da geçerlidir, çünkü metin çıkarıldıktan sonra kaydedilmiş bir
  fingerprint o aradaki değişikliği göremez. `observed` derin modda kaynağın güncel
  fingerprint'idir; kabul edilmiş bir değişiklik o kaynağa bağlanır ve sonraki bir
  değişiklik yeniden raporlanır. Kabul kaydı yalnız `observed` değerinin ait
  olduğu modda değerlendirilir (fingerprint derin modda, boyut ve tarih normal
  modda, HTTP durumu ikisinde de). Fingerprint'i olmayan belge `no_fingerprint`
  altında listelenir, hiçbir zaman değişmemiş sayılmaz (boyutu değişen BDDK dosyası
  yine değişmiş sayılır); `not_checked` gibi exit code'u etkilemez. `--deep`
  olmadan kontrol eskisi gibi çalışır. JSON rapora `deep` ve `no_fingerprint`
  anahtarları eklendi; mevcut anahtarların hiçbiri değişmedi. Schema sürümü farklı
  bir corpus dosyasında kontrol, hiçbir istek yapmadan çözümüyle birlikte exit 1
  verir.
- Seed'in baseline'ı (330 belge): 248 BDDK belgesinde 2026-11-14 22:46 UTC'deki
  tazelik yoklamasında BDDK'nın sunduğu PDF'in SHA-256'sı; 2026-11-15'te eklenen 12
  BDDK belgesinde sync'ten yaklaşık iki dakika sonra indirilen PDF'ler; 70 mevzuat
  belgesinde 2026-11-15 20:16 UTC'de çekilen resmî metin (her sayfanın belgenin
  kendisi olduğu, yani hata sayfası olmadığı, saklı metinle ortak bir tarih
  taşıdığı ve ondan çok kısa olmadığı denetlendi). Bu baseline, saklı metnin o
  baytlardan çıkarıldığının kanıtı değildir: eski belgelerde tek bağ, saklı
  `file_size`'ın sunulan boyuta eşit olmasıdır. `source_fingerprint_at` bunu
  gösterir; yalnız sync'in kaydettiği fingerprint'te `downloaded_at`'e eşittir.
  `kgk_tms_12` ve `rg_32202_20230526_6` (host'ları allowlist dışında) fingerprint
  taşımaz ve "not checked" kalır; allowlist genişletilmedi. 332 kaydın diğer
  alanları `main` ile bayt bayt aynıdır, `seed_data/embeddings/` değişmedi; seed'den
  yapılan build hiçbir chunk embed etmez ve export seed'i bayt bayt geri verir.
  Build fingerprint'inin seed bölümü yeni alanlar yüzünden değişti.
- Ölçüm (2026-11-15): normalizasyonun kararlılığı için 70 resmî metin 33 dakika
  içinde altı kez çekildi (ikisi yoklama, biri sync yolundan, ana sayfa üzerinden,
  sync'in kendi client'ı ve User-Agent'ı ile, üçü derin çalıştırmalarda); 70
  fingerprint'in hepsi aynı kaldı (sync yolunda 69: `mevzuat_20145885`'in eski
  `http://` kaynak adresini sync zaten reddediyor). 33 saniye arayla yapılan iki
  çekim bayt bayt aynıydı; sync yolundan indirilen üç BDDK dosyası da seed'deki
  fingerprint'i verdi. Seed'den kurulan corpus'a karşı 13 dakika içindeki üç derin
  çalıştırmanın her biri 20-27 saniye sürdü, 338 yanıt ve 63,4 MB indirdi (normal
  çalıştırma: 23 saniye, 13,9 MB; süreç içinde, sınırlı fetch etrafında sayıldı),
  260 BDDK ve 70 mevzuat
  kaynağını değişmemiş buldu, dört kabul edilmiş bulgu dışında bir şey raporlamadı
  (exit 0) ve dosyanın SHA-256'sı değişmedi.
- Derin kontrolün de göremedikleri: değişmeyen bir bağlantının arkasındaki ek
  dosyası veya ZIP, dosyası değişen bir formül ya da tablo görseli, resmî metinde
  yalnız işaretlemenin (bağlantı, öznitelik, stil) değişmesi, bir metnin çıkarılması
  ile baseline'ın kaydı arasında tarih getirmeyen bir değişiklik, hâlâ listelenen
  catalog kayıtlarının başlık, tarih veya kategori değişiklikleri ve allowlist
  dışındaki host'ların belgeleri.
- Yükseltme notu: schema değiştiği için 2026-11-15'ten önce kurulmuş yerel corpus
  dosyası (schema sürümü 1) yazarlarca reddedilir, `serve` ve `bddk-mcp info` onu
  hazır saymaz, `check-updates` exit 1 verir. Dosyayı silip `bddk-mcp build`
  çalıştırın (sahibinin onayıyla); vektörler `seed_data/embeddings/`'ten gelir,
  hiçbir chunk embed edilmez (2026-11-15'te 44 saniye). Container image yeni dosya
  kurduğu için etkilenmez.

### Düzeltildi — sync önce PDF'in metin katmanını okur, model OCR yalnız taranmış PDF'te (2026-11-15)

Sync zinciri lightocr, pdftotext, markitdown sırasındaydı: CUDA olan bir host'ta
metin katmanı kusursuz PDF'ler de sayfa görüntüsünden model OCR ile okunacaktı.
Aynı gün yapılan karşılaştırmada LightOnOCR-2-1B, 3-1B ve 3-4B, 45 BDDK sayfasında
PDF'in metin katmanına göre kelimelerin yaklaşık %2'sini atladı veya değiştirdi;
aralarında anlamı değiştirenler var ("Dilimlenmiş" yerine "Dilimlenmemiş",
"13 üncü maddede" yerine "13 üçüncü", hemen her geçişte "fıkra" yerine "fikra")
ve tablolarda rakam düştü. Seed'in 332 belgesinin hiçbiri modelle çıkarılmadı.

- Zincir artık her host'ta pdftotext, markitdown, lightocr sırasındadır. Model,
  ancak iki metin katmanı okuyucusu da hiçbir şey ya da `BDDK_OCR_MIN_CONTENT_LEN`
  (varsayılan 500) karakterden kısa metin döndürdüğünde, yani taranmış PDF'te
  devreye girer. LightOCR'ın kullanılamadığı host'ta (CUDA yok ve
  `BDDK_LIGHTOCR_DEVICE` `cpu` değil; seed'in bütün belgeleri böyle üretildi)
  davranış değişmez.
- `BDDK_PREFER_HTML_FOR_MEVZUAT=auto` model backend'i olduğunda PDF'i seçiyordu;
  artık her host'ta HTML-first'tür, böylece CUDA host'u da mevzuat.gov.tr'nin
  resmî konsolide metnini CPU host'u gibi saklar. `false` eskisi gibi kapatır.
- `lightocr` içeren bir extraction method artık formula-aware sayılmaz
  (`+manual_latex` sayılmaya devam eder). `lightocr` metninin `get_bddk_document`
  sayfaları ve section sonuçları, metnin modelle üretildiğini ve kaynakla
  karşılaştırılmadığını söyleyen bir uyarı taşır (section bayrağı
  `model_ocr_unverified`); `search_document_store` sonuçları ve
  `get_document_history` bu uyarıyı taşımaz. Metin değerlendirmesi ve
  quality policy sürümü (v9) değişmedi; seed'den kurulan corpus'un quality
  taraması öncesinde ve sonrasında bayt bayt aynıdır.
- LightOCR modeli artık `trust_remote_code=False` ile yüklenir. Sabitlenen model
  deposunda Python dosyası yok (GPU makinesindeki önbellekte doğrulandı), bu
  yüzden davranış değişmez; `LIGHTOCR_MODEL_NAME` ile başka bir depo verilirse
  o deponun kodu çalıştırılmaz, yükleme hata verir.
- Kapsanmayanlar: yeterince uzun ama yanlış harflerden oluşan bir metin katmanı,
  yalnız tarayıcının gömdüğü OCR katmanını veya 500 karakteri aşan sayfa
  kalıntısını taşıyan bir tarama, kısmen taranmış PDF. markitdown'un `cid:`
  işaretleri storage temizliğinde silindiği için böyle bir metin `cid` sinyali
  olmadan saklanır; U+FFFD korunur ve belgeyi `fail` yapar. Bunlar elle onarılır:
  `sync --force` aynı PDF'te aynı zinciri çalıştırıp aynı metni döndürür ve tek
  bir belgeyi modele gönderen bir komut yoktur. CUDA yolu bu makinede çalıştırılmadı;
  zincir fake backend'lerle test edildi.

### Düzeltildi — kısaltma başlıklı maddeler ve madde sonundaki kısa liste maddeleri (2026-11-15)

Section parser iki boşluğu kapattı; chunker değişmedi.

- `1341`'de dört madde, yaklaşımın kısaltmasıyla başlıklı (`MK-İDDY` 15, `MK-SY` 16,
  `MK-DDDY` 18, `MK-İDEY` 21). Parser büyük harfli her satırı yapısal başlık sayıp
  reddettiği için bu maddeler başlıksız kalıyor, üçünün başlığı hiçbir section'a
  bağlı olmayan 7-9 karakterlik ayrı bir chunk oluyordu. Tire ile birleşmiş kısa büyük
  harf grupları artık maddenin başlığıdır: section başlık satırından başlar ve heading
  olarak kısaltmayı taşır. Grup uzunluğu sınırı (en fazla beş harf) `ADI-SOYADI` gibi
  bir form alanını dışarıda tutar.
- Bir sonraki maddenin başlığını önceki section'dan ayıran kırpma, bir hükmü kapatan
  kısa harfli liste maddesini de kesiyordu: `1336` madde 37'nin `a) TRSY$_{Basit}$` …
  `c) TRSY$_{KASP}$` listesi hiçbir section'a bağlı değildi; `1040`'ta `c) Limitler,`
  ve `mevzuat_16071` madde 28'de mülga `c)`/`ç)` bentleri komşu section'a yanlış
  bağlanıyordu. Harfli liste maddesi artık hükmün içeriğidir.

332 belgeden yalnızca bu dördünün section ya da chunk'ları değişti; corpus 12.843
yerine 12.837 chunk tutuyor. Bu dört belgenin `.npy` embedding dosyaları ve manifest
kayıtları yenilendi; `documents.json` ve `decision_cache.json` değişmedi, yeni seed'den
yapılan build hiçbir chunk embed etmiyor. Seed'de hiçbir section'a bağlı olmayan span
sayısı 30'dan 26'ya indi.

### Eklendi — corpus'u güncel tutma: `check-updates` ve `sync --add` (2026-11-15)

Yeni ve değişen BDDK belgelerini bulmak artık elle yazılan script'lerle değil,
paketli CLI ile yapılıyor.

- `bddk-mcp check-updates [--corpus PATH] [--json]` yalnızca okur: corpus
  dosyasını read-only açar, catalog sayfalarını mevcut client, host allowlist'i
  ve aynı eşzamanlılık sınırıyla (en fazla 5 istek) çeker, hiçbir dosyaya
  yazmaz. Her sayfa için kaç kayıt okunduğunu ya da neden okunamadığını yazar;
  bir sayfanın hatası diğerlerinin sonucunu gizlemez.
  - Yeni: sitenin listelediği, corpus catalog'unda olmayan kayıtlar. 49, 50,
    51, 54, 58 ve 63 numaralı sayfalar kapsam dışı kayıtlar hariç tam olarak
    tutulduğu için bu sayfalardaki her eksik kayıt yenidir. 56 ve 55 numaralı
    sayfalarda bilerek seçilmemiş yaklaşık 780 eski karar bulunduğundan orada
    yalnızca catalog'daki en büyük BDDK numarasından büyük numaralı kayıt yeni
    sayılır; 55 numaralı sayfa (Resmi Gazetede Yayımlanan Kurul Kararları) ayrı
    bir grup olarak raporlanır.
  - Listelenmeyen: hiçbir sayfanın listelemediği catalog kayıtları. Başka bir
    bölüme taşınmış, elle eklenmiş ve siteden kaldırılmış belge aynı görünür;
    bir sayfa okunamadıysa liste eksik olarak işaretlenir.
  - Değişen: BDDK belgesinde sitenin HEAD yanıtında bildirdiği boyut (indirme
    yapılmaz) saklanan `file_size` ile karşılaştırılır; mevzuat.gov.tr
    metninde resmî konsolide metinde geçen ama saklanan metinde geçmeyen
    tarihler (GG.AA.YYYY veya GG/AA/YYYY) aranır. Bir değişiklik, Resmî
    Gazete tarihini satır içi notla (`(Değişik:RG-…)`), dipnotla ya da sondaki
    değişiklik tablosuyla metne getirir. Saklanan metinle hiçbir tarihi
    paylaşmayan veya onun dörtte birinden kısa bir resmî metin değişmemiş
    sayılmaz, hata olarak raporlanır (büyük olasılıkla bakım veya hata
    sayfası). Onarılmış bir metin kaynağıyla hiçbir zaman birebir aynı
    olmadığından saklanan metin yeni bir çıkarımla karşılaştırılmaz.
  - Exit code: 0 raporlanacak bir şey yok, 3 raporlanacak bir şey var, 1 hata
    (rapor yine yazılır), 2 kullanım hatası. `--json` zaman damgası içermeyen,
    kayıtları sayfa sırasına ve numaraya göre dizen tek bir JSON nesnesi
    yazar; zamanlanmış bir görev iki çalıştırmayı karşılaştırabilir.
  - Kabul edilmiş bulgular: işlem gerektirmeyen, gözden geçirilmiş bulgular
    `bddk_mcp/ingest/accepted_findings.yml` registry'sinde durur (paketle
    gelir, check çalışırken yüklenir ve doğrulanır; bozuk bir registry
    hatadır). Her kayıt bir belge numarası için tek bir bulguyu (`not_listed`,
    `new`, `new_on_page_55`, `changed`) tek satırlık gerekçe ve gözden geçirme
    tarihiyle kabul eder. Kabul edilen bulgu "Accepted" grubunda (`--json`'da
    `accepted`) listelenir ve exit code 3'e sayılmaz. `changed` kabulü
    yalnızca check'in `observed` alanında yazdığı değerle (bildirilen boyut,
    `HTTP 404` veya mevzuat metninde yalnız resmî metinde geçen tarihler)
    birlikte verilebilir; sonraki, farklı bir değişiklik eşleşmez ve yeniden
    raporlanır. `changed` kabulü yasaklanmadı, çünkü onu temizlemenin tek
    başka yolu yeniden sync'tir ve bu onarılmış metni yeni bir çıkarımla
    değiştirir. Bulgusu artık görülmeyen kayıt "Stale acceptances"
    (`stale_acceptances`) altında "kaydı silin" diye raporlanır, çalıştırmayı
    başarısız saymaz ve yalnızca çalıştırma onu değerlendirebildiyse (bütün
    sayfalar okunduysa, kaynak kontrol edildiyse) stale sayılır. İlk kayıtlar:
    elle eklenmiş üç catalog kaydı (`kgk_tms_12`, `mevzuat_6362`,
    `rg_32202_20230526_6`) ve 55 numaralı sayfadaki, seçilmeyen 04.11.2026
    tarihli faaliyet izni kaldırma kararı `1350`. Pull request 207'nin seed'inden
    kurulan 332 belgelik corpus'a karşı canlı çalıştırma exit code 0 ile bitti
    (dört kabul edilmiş bulgu, başka bulgu yok); dört belge eklenmeden önceki
    328 belgelik seed 3 veriyordu.
  - Göremedikleri: aynı boyutta değiştirilmiş bir BDDK dosyası; resmî metne
    yeni bir tarih getirmeyen bir mevzuat değişikliği (düzeltme, metnin zaten
    andığı bir tarihte yapılan ikinci değişiklik, resmî HTML'de bulunmayan bir
    ek); 55 ve 56 numaralı sayfalarda
    atlanmış eski bir kaydın gözden geçirilip geçirilmediği (herhangi bir belge
    eklenince eşik yükselir); hâlâ listelenen kayıtların başlık, tarih veya
    kategori değişiklikleri; allowlist dışındaki host'ların belgeleri. Her
    belge için gerçek değişiklik tespiti, `sync`'in her indirilen kaynak için
    bir parmak izi (SHA-256 ve bildirilen boyut) saklamasını gerektirir; bu bir
    schema kararıdır ve verilmedi.
  - 2026-11-15'te 328 belgelik seed'e karşı: yeni olarak `16`, `1336`, `1340`,
    `1341`; 55 numaralı sayfada yeni olarak `1350`; listelenmeyen olarak üç
    elle eklenmiş kayıt (`kgk_tms_12`, `mevzuat_6362`, `rg_32202_20230526_6`);
    değişen olarak yalnızca 2026-11-15'te seed'e yamanan sekiz BDDK belgesi
    (seed'deki `file_size` değerleri yamalı metnin boyutu; canlı boyutlar
    sync anındaki boyutlarla aynı). 248 BDDK ve 70 mevzuat kaynağı bu
    sinyallere göre değişmemişti.
- `bddk-mcp sync --add ID [--add ID ...]`: adı verilen belgeleri canlı catalog
  sayfalarından alıp corpus catalog'una ekler ve yalnızca onları sync eder;
  diğer catalog kayıtları olduğu gibi kalır. Birden çok sayfanın farklı
  kayıtla listelediği belgeyi refresh ile aynı sayfa sırasına göre alır ve
  çıktıda adını yazar. Catalog'da zaten bulunan, hiçbir sayfanın
  listelemediği, tek bir sayfanın çelişen kayıtlarla listelediği veya kapsam
  dışı bir numarayı catalog'a tek satır yazmadan reddeder; yalnızca BDDK numarası veya
  `mevzuat_<numara>` kabul eder; `--refresh-catalog` ve `--doc-id` ile
  birlikte kullanılamaz. İndirme veya çıkarım başarısız olursa catalog satırı
  kalır, hata `sync_failures`'a yazılır ve komut 1 ile çıkar; `sync --doc-id ID`
  yeniden dener. Eklenen belge backend'in yöntem adını (`pdftotext_degraded`) ve
  sayfadaki kaynak adresini taşır; seed'e alınmadan önce gözden geçirilmelidir.
  `check-updates` hiçbir şey eklemez.
- 51 numaralı sayfa (Banka Kartları ve Kredi Kartları Kanununa İlişkin
  Düzenlemeler) artık accordion değil, tek bir tablo; yeniden okunuyor
  (kategori "Banka Kartları").
- `sync --refresh-catalog` yeniden çalışıyor. 49 ve 51 numaralı sayfalar 5464
  sayılı Kanun'u farklı başlık ve kategoriyle listeliyordu ve refresh bu
  çelişkide duruyordu. Artık birden çok sayfa bir belgeyi farklı kayıtla
  listelediğinde, sabit `CATALOG_PAGE_PRECEDENCE` sırasında önce gelen
  sayfanın kaydı geçerli olur: önce durum sayfaları 63 (Mülga Düzenlemeler) ve
  58 (Düzenleme Taslakları), böylece yürürlükten kalkmış veya taslak bir metin
  hiçbir zaman yürürlükte görünmez; sonra tür sayfaları 49 (Kanunlar), 56 ve
  55 (Kurul Kararları); en son konu sayfaları 50, 54 ve 51. Çözülen her
  çelişki refresh çıktısında belge numarası ve korunan sayfayla yazılır; tek
  bir sayfadaki çelişki hâlâ hatadır ve son geçerli catalog korunur.
  2026-11-15 sayfalarında böyle tek belge `mevzuat_5464` idi; korunan 49
  numaralı sayfanın başlığı ve kategorisi saklanan catalog kaydıyla aynı.
  Refresh, catalog'u sayfaların listelediği her şeyle değiştirir: bu seçilmiş
  corpus'ta 332 kayıtlık catalog'a karşı 594 kayıt yayımlar, 56 numaralı
  sayfanın seçilmemiş 316 kararını ekler, 54 kaydı düşürür (yalnız 55
  numaralı sayfada listelenen 51 karar ve elle eklenmiş üç kayıt), 47
  `source_url` değerini eski `Metin.Aspx` bağlantılarına döndürür, iki başlığı
  değiştirir ve 636 ile 774 numaralı kararların elle düzeltilmiş tarihlerini
  geri alır. Seçilen belgeleri eklemenin yolu `sync --add`'dir.
- pdftotext backend'i metni `pdftotext_layout` seed metinlerinin kuralıyla
  saklıyor: satır başı ve sonu boşlukları atılıyor, Kurul Kararlarındaki yan
  yana "Karar Sayısı: N      Karar Tarihi: D" satırı iki paragraf oluyor, art
  arda boş satırlar teke iniyor; kelimeler değişmiyor, satır içindeki diğer
  geniş boşluklar tablo sütunu olabileceği için kalıyor. Yeni sync edilen
  kararlar için elle normalleştirme gerekmiyor.
- LightOCR backend'i `do_sample=False` ile çalışıyor; aynı PDF aynı metni
  veriyor (modelin generation config'i `do_sample: true` idi).
- `scripts/patch_doc.py` metin onarımında `file_size` değerini artık
  değiştirmiyor: bu değer indirilen kaynak dosyanın boyutudur. Bu dalın
  seed'inde sekiz BDDK belgesi hâlâ yamalı metnin boyutunu taşır; pull request
  207'nin seed'i yamanan on iki belgenin gerçek boyutunu geri koyar.

### Değişti — arama: aynı başlığı taşıyan kararlarda en yeni önce (2026-11-15)

Yalnızca `search_document_store`'un sıralaması ve cevap metni değişti; corpus,
şema, chunk, embedding, bölüm araçları ve katalog araması değişmedi.

**Müfettişin fark edeceği şeyler (kısa özet).**

- "kredi kartı asgari ödeme tutarı" sorusunda Kredi Kartı Asgari Ödeme Tutarının
  Değiştirilmesi Hk. Kurul Kararı'nın 01.10.2026 tarihli ve 11581 sayılı olanı
  (belge 1349; asgari tutarı yeniden belirliyor) artık 3. sırada, aynı başlığı
  taşıyan daha eski 26.09.2024 tarihli ve 10970 sayılı karar (belge 1255) ise 6.
  sırada (önceden 1255 3., 1349 6. sıradaydı). Sorgunun bütün kelimeleri
  bir başlıkta geçiyorsa ve o başlığı aynı banttaki (strong, moderate, weak,
  keyword) birden fazla tarihli hit taşıyorsa, bu hit'ler kendi tuttukları
  sıralarda en yeniden eskiye dizilir.
- Yer değiştiren hit bunu söyler: satırında "placed by decision date" notu,
  yapılandırılmış sonuçta `same_title_newest_first: true` var. Bu hit'in gösterilen
  relevance'ı altındaki bir hit'inkinden düşük olabilir (1349 %93,5, altındaki
  1255 %99,0).

**Ayrıntılar.**

- Kural `_newest_first_in_title_series` (`bddk_mcp/store/vector_store.py`).
  "nedir", "ve", "ile" gibi işlev kelimeleri ve tek harfler sayılmaz. Beş ve daha
  uzun harfli kelime, çekime dayanıklı anahtar kelime geçişindeki gibi kök
  önekiyle (`fts_prefix_stem_query`) başlayan bir başlık kelimesinde geçmiş sayılır
  ("tutarı" → "tutarının"); kısa kelime bir başlık kelimesinin başında, sayı ise
  kendisi olarak geçmelidir. Başlıklar, arama normalleştirmesinden sonra kelimeleri
  aynıysa aynıdır: tek kelimesi farklı başlık (602/624 ile 636 arasındaki "bir")
  ayrı bir metindir. Tarihsiz hit, başka başlık, başka banttaki aynı başlık ve
  tamamı sorguda geçen başlık sırasını korur; aynı tarih iç skor sırasını korur.
- Uygulama sırası: önce tavandaki kararların tarih sırası, sonra bu kural, sonra
  TASLAK/MÜLGA sınıfı, en sonda sorgunun adlandırdığı belgeler; hepsi `limit`'ten
  önce. Kural tavan sırasından sonra çalışır, böylece tavan sırası aynı başlığın
  eski kararını yeniden yukarı alamaz. Başlığın tamamı sorgudaysa o başlığı
  taşıyan bütün belgeler zaten adlandırılmış belge olarak en başa, en yeni önce
  gelir; bu kural onları değiştirmez.
- Yapıştırılan bir gövde cümlesi başlıkta olmayan kelimeler taşır (şirket adı,
  tarih, oran), bu yüzden kural çalışmaz. Paylaşılan başlıklı 17 grubun bütün
  belgelerinin gövdesi satır, satır içinde ".", ":" veya ";" ile bölünen parça ve
  paragraf olarak denendi (satır kaydırmasında bölünen cümleler yeniden
  birleştirilmedi; ilk 480 karakter ve ilk sekiz kelime). Paragrafların hiçbiri
  koşulu sağlamadı; sağlayanlar gövdede başlığı tekrar eden ve yalnızca başlık
  kelimelerinden oluşan satır ve parçalardır (31 sorgu, hepsi
  gayrimenkul değerleme serilerinden, örneğin "değerlemesi” hizmeti verme yetkisi
  verilmesine,"). Bu 31 sorguda kaynak belge 1. sırada 1/1 kaldı (679, serinin en
  yeni kararı), ilk 3'te 3'ten 2'ye düştü (641: 3.'den 8.'ye), ilk 10'da 12'den
  14'e çıktı; bu parçalar serinin öteki kararlarında da başlık kelimeleri olarak
  geçtiği için kaynağı ayırt etmez.

**Ölçüm** (328 belgelik corpus, gerçek embedding modeli; değişiklikten önceki
`origin/main` ile karşılaştırma):

| Ölçüm | Önce | Sonra |
| --- | --- | --- |
| 78 denetim sorusu, `search_document_store` belge hit@1 / hit@10 | 52/71, 68/71 | 52/71, 68/71 |
| Bölüm araması hüküm hit@1 / hit@10 | 29/71, 53/71 | 29/71, 53/71 |
| Kendi başlığıyla 1. sıra / ilk 10 | 327/328, 328/328 | 327/328, 328/328 |
| 267 denetim cümlesi, cümlenin kendisi: ilk sıra / ilk 10 | 186, 247 | 186, 247 |
| 267 denetim cümlesi, ilk sekiz kelime: ilk sıra / ilk 10 | 185, 239 | 185, 239 |
| 24 sağlamlık girdisi, sorun | 0 | 0 |

Hiçbir sorunun altın belgesinin, hiçbir belgenin kendi başlığıyla aramadaki ve
hiçbir cümlenin kaynak belgesinin sırası değişmedi. Kural 78 soruda bir kez
çalıştı (A06 "yeniden yapılandırma kredi": 1301 ve 1325 ilk 10'un dışında yer
değiştirdi, görünen sonuç aynı); 328 başlık aramasında görünen değişiklik iki
yerde: "SYR Hesaplamasına İlişkin Değişiklikler Hk" (1085) aramasında aynı adlı beş
karar 1317, 1263, 1207, 1157, 1109 sırasına girdi; "Kredi Vade Sınırları Hk Kurul
Kararı" (795) aramasında 1348 1259'un önüne geçti; mevzuat_21192'nin başlık
aramasında 744 ile 759 ilk 10'un dışında yer değiştirdi. Başlığın tamamı sorgudaysa
kural o başlığı atlar (o belgeler adlandırılmış belgedir), bu yüzden öteki başlık
aramalarında çalışmadı ve adlandırılmış belgeler işaret taşımaz.

**Bedeller.** Kural aynı başlığın yeni kararının eskisinin yerini aldığını
varsayar; "Pandemi Döneminde Alınan Kararlar Hk Kurul Kararı" gibi farklı
önlemleri aynı başlıkla duyuran serilerde de en yeni önce gelir. Ölçülen en büyük
ters sıra burada: "pandemi döneminde alınan kararlar" sorgusunda 806 (08.12.2020,
%96,9) 1. sıradan 3. sıraya indi, önüne 1059 (16.09.2021, %80,1) ve 1030
(17.06.2021, %75,4) geçti. Başlık kelimesinin
öneki olmayan bir çekim kuralı çalıştırmaz: "kredi kartları asgari ödeme
tutarları" sorusunda 1255 hâlâ 1349'un önünde ("kartları", "kartı"nın öneki
değil). Başlıkta olmayan tek bir kelime de ("2024", "güncel") kuralı durdurur;
"güncel" ve "nedir" eklenmiş sorgularda iki karar zaten tavanda olduğu için tavan
sırası 1349'u öne alıyor.

**Yükseltme notu.** Yeniden derleme gerekmez. MCP sözleşmesi yalnızca eklemedir:
`DocumentSearchItem` içinde yeni isteğe bağlı çıktı alanı
`same_title_newest_first`; tool açıklaması ve `relevance`, `relevance_clamped`
alan açıklamaları yeni sırayı anlatır.

### Eklendi — seed'e bekletilen dört belge: 16, 1340, 1336, 1341 (2026-11-15)

Aynı kontrolden çıkan ve çıkarım hatası yüzünden bekletilen dört belge onarılıp
`seed_data/`'ya eklendi. Onarım otomatik bir hat üzerinden yapıldı: metin PDF metin
katmanından gelir (glyph boyutu ve taban çizgisinden alt/üst simge ve dipnot işareti,
gömülü font çizimlerinden eşlenmemiş matematik harfleri); formül ve tablo bölgelerini
bir OCR modeli (LightOnOCR-3-4B) taslak olarak okur; otomatik kontrolleri geçemeyen
bölgeleri ve bütün tabloları bir ajan sayfa görüntüsüyle karşılaştırarak düzeltir.

- `16` Kredi Kartı Taksit Sınırları ve Yasakları (BDDK "Banka Kartları" bölümü,
  dipnotlu konsolide metin), `pdftotext_layout`. Rakamlara yapışık dipnot işaretleri
  ayrıldı ve üst simge yazıldı (`uygulanmasına,$^{1}$ $^{2}$ ...`, 28 yer); dipnotlar
  gövdeden sonraya alındı, kapanış satırı yeniden 4. maddenin ardında. Kelimeler metin
  katmanıyla aynı, yalnızca sıra değişti. Model kullanılmadı.
- `1340` Bankaların Kaldıraç Oranı Ölçümüne İlişkin Yönetmelik Taslağı ve Genel
  Gerekçe, `pdftotext_layout`. Düzleşmiş alt simgeler geri getirildi
  (`YM=maks{CPD-NDT$_{a}$+NDT$_{v}$,0}`, 5 yer); başka kelime değişmedi. Model
  kullanılmadı.
- `1336` Temel Piyasa Riskine Esas Tutarın Standart Yaklaşım ile Hesaplanmasına
  İlişkin Tebliğ Taslağı ve Genel Gerekçe, `pdftotext_layout+manual_latex`. 92 formül
  bölgesi LaTeX, 24 tablo bölgesi 14 Markdown tablosu (sayfa sonunda bölünen tablolar
  birleştirildi). Formüllerin 41'i otomatik kabul edilip değişmeden kaldı; 49'u ve
  bütün tablolar sayfa görüntüsüyle karşılaştırılarak düzeltildi ya da yeniden yazıldı.
  Bölgeler dışındaki 13.532 kelime metin katmanıyla birebir aynı.
- `1341` Menkul Kıymetleştirme Riskine Esas Tutarın Hesaplanması Hakkında Tebliğ
  Taslağı ve Genel Gerekçe, `pdftotext_layout+manual_latex`. 14 formül (7'si otomatik,
  7'sinde `K_{IDD}` → `K_{İDD}` düzeltmesi) ve 7 tablo bölgesi (5 tablo). Bölgeler
  dışındaki 18.616 kelime metin katmanıyla aynı; beş yerde yalnızca simge işaretlemesi
  düzeltildi.

Bilinmesi gerekenler: birleşik hücreler her satırda tekrar yazıldı; sayfa sonunda
devam eden birleşik hücrelerin ikinci sayfada boş basılan 12 hücresi, belgenin kendi
metninden doğrulanan değerle dolduruldu (1336 Tablo 3, 6, 8, 14). 1336'da iki formül
basıldığı gibi bırakıldı, muhtemel dizgi kusurlarıyla birlikte (`\sum_k IWD_kI` ve üs
olarak italik `a`). Otomatik kabul edilen 30 formül ikinci kez okunmadı (ikinci okuma
20 formüllük örneklemde 20 doğru verdi). Bakımcı dört metinden örneklem okudu: 16'nın
1. sayfası, 1340'ın 8. maddesi, 1336'nın 25. ve 37. sayfaları, 1341'in 13. sayfası.

Corpus artık 332 belge, 9.630 section, 12.843 chunk. Kalite taraması 331 belgede
bulgu vermiyor; `1336` `warning` etiketi alıyor, çünkü kaynak metin aynı fıkrayı dört
maddede tekrarlıyor (`repeated_para_blocks_gt2`; PDF'te doğrulandı, çıkarım hatası
değil).

### Eklendi — seed'e dokuz yeni belge (2026-11-15)

BDDK sitesinde 2026-11-15'te yapılan kontrolden çıkan dokuz belge `seed_data/`
içine eklendi; seed 319 belgeden 328 belgeye çıktı. Mevcut 319 belgenin, katalog
kayıtlarının ve `.npy` embedding dosyalarının hiçbiri değişmedi.

- Kurul Kararları: Kredi Kartı Asgari Ödeme Tutarının Değiştirilmesi Hk. (1349;
  01.10.2026, 11581), Cep Telefonu Alımlarında Kredi Vade Sınırlarında Değişiklik
  Yapılması Hk. (1348; 01.10.2026, 11582), Bankaların Hisse Geri Alımları Hk. (1346;
  17.09.2026, 11571), Tasarruf Finansman Şirketlerinin Faaliyetleri Hk. (1344;
  30.07.2026, 11537), Kalkınma ve Yatırım Bankalarının Kredi Sınırları Hk. (1343;
  30.07.2026, 11539), 8 adet şirketin gayrimenkul değerleme hizmeti verme
  yetkisinin iptal edilmesine ilişkin Kurul Kararı (1337; 11.06.2026, 11471).
- Düzenleme taslakları (karar tarihi ve numarası yok): Bankaların Özkaynaklarına
  İlişkin Yönetmelikte Değişiklik Yapılmasına Dair Yönetmelik Taslağı ve Genel
  Gerekçe (1342) ile Faktoring İşlemlerinde Uygulanacak Usul ve Esaslar Hakkında
  Yönetmelikte Değişiklik Yapılmasına Dair Yönetmelik Taslağı ve Genel Gerekçe (1339).
- Mevzuat: Banka Kartları ve Kredi Kartları Hakkında Yönetmelik
  (`mevzuat_11180`, mevzuat.gov.tr).
- Sekizi PDF metin katmanından `pdftotext_layout` ile çıkarıldı; boşluklar seed
  kuralına göre normalleştirildi, kelimeler değişmedi. `mevzuat_11180`
  mevzuat.gov.tr HTML metnidir (`html_parser`).
- Aynı kontrolde bulunan dört yeni belge (`16`, `1336`, `1340`, `1341`) çıkarım
  kusurları nedeniyle seed'e alınmadı; çıkarımları onarılana kadar bekletiliyor.
- Sayılar: 328 belge, 9.202 bölüm, 12.302 chunk (önceden 319 belge, 9.029 bölüm,
  12.091 chunk). `pdftotext_layout` belge sayısı 233'ten 241'e çıktı.
  `bddk-mcp build` embedding cache'ini kullandı: 12.302 chunk'ın hiçbiri yeniden
  gömülmedi.

### Değişti — arama: sorgunun adlandırdığı belge, kısa adla madde atfı, tanım ve kavram soruları (2026-11-15)

Aynı denetimin üç bulgusu düzeltildi. Corpus, şema, chunk, bölüm ayrıştırıcısı ve
embedding değişmedi; yeni tool ve yeni tool argümanı yok.

**Müfettişin fark edeceği şeyler (kısa özet).**

- `search_document_store`: başlığının tamamı sorguda geçen belge ya da sorgu
  "5411 sayılı Kanun" diyorsa (her hâl ekiyle) `mevzuat_5411` en başta gelir
  (`match_type` `named`, semantik skor yok). "Karşılık Yönetmeliği uygulamasına
  ilişkin Kurul Kararı" artık 283 ve 284'ü ilk iki sırada listeliyor; "5411 sayılı
  Kanunun 54 üncü maddesi" Bankacılık Kanunu'nu 4. sıradan 1. sıraya aldı.
- `search_document_sections`: bölüm atfının yanındaki kelimeler bir belgeyi
  adlandırıyorsa ("Kredi İşlemleri Yönetmeliği madde 5", "Bankacılık Kanunu geçici
  madde 5") arama o belgeyle sınırlanır ve not belgeyi başlığıyla söyler. Ad birden
  fazla başlığa eşit uyuyorsa hiçbir belge seçilmez, adaylar notta sayılır.
- Soru cümlelerinde "demektir", "kadar", "en az" ve "gereken" artık zorunlu kelime
  değil; "tanım"/"tanımı" hiçbir zaman zorunlu değil. Belge kapsamı ve `section_type`
  olmadan yapılan bölüm aramasına `search_document_store`'un ilk güçlü ya da orta
  semantik chunk sonucunun bölümü (bir tane) eklenir; `chunk_match` `semantic` ile ve
  bir uyarıyla işaretlenir, kelime eşleşmesi değildir.

**Ayrıntılar.**

- Adlandırma (`_named_documents`, `bddk_mcp/store/vector_store.py`): tanım
  `_title_in_query`'nin tek tanımıdır; belge tipi kelimesi (yönetmelik, tebliğ,
  genelge, rehber, karar, kanun, taslak) ve sayı taşımayan, en çok dört kelimelik bir
  başlık ("Yabancı bankaların kredi sınırları", "Bankalar/Şirketler Tekdüzen Hesap
  Planı") yalnızca sorgunun tamamıysa adlandırır. Sıra: başlıkla adlandırılan
  numarayla adlandırılan kanundan önce, uzun başlık önce, yazıldığı gibi (büyük/küçük
  harf hariç, noktalama dahil) geçen başlık yalnızca normalleştirmeyle eşleşenden
  önce, sonra en yeni karar tarihi, tarihsizler sonda. Belge hybrid sonucunun
  chunk'ıyla, yoksa ilk chunk'ıyla gelir; `category` filtresi uygulanır. Sözleşmede
  tek değişiklik yeni `match_type` değeri `named`; sunucu talimatı artık dört
  keyword türü sayıyor.
- Belge tanıma (`identify_instrument`, `bddk_mcp/ingest/client.py`, katalog
  aramasının kelime eşlemesi): bölüm atfı dışında kalan kelimelerde bir belge tipi
  kelimesi bulunmalı, aday o tipte olmalı (katalog kategorisinin tipi, karma
  bölümlerde başlığın son tip kelimesi) ve diğer her kelime başlığın bir kelimesi ya
  da aynı kökün çekimi olmalı ("Karşılık" "Karşılıklara"ya ulaşır, "Karşılama"ya
  ulaşmaz). Belge, kelimeleri o tipte taşıyan tek başlıksa ya da birkaç aday
  arasında ad başlığının tamamını karşılayan tek başlıksa seçilir; kelimeleri
  taşıyan birkaç başlıktan kısa olanı yalnızca kapsam oranıyla öne geçmez
  ("Sermaye Yeterliliği Yönetmeliği" ve "Finansal Tablolar Tebliği" iki adayı
  sayar, hiçbirini seçmez: ilk sürüm kısa başlıklı olanı seçiyordu, 545 iki
  kelimelik adın 65'inde). Eşit kapsamda TASLAK/MÜLGA belge geri çekilir, ad sınıfı
  söylüyorsa o sınıf kazanır. Tek kelimelik ad yalnızca o tipte o kelimeyi taşıyan
  tek başlığı seçer ("Bankalar Yönetmeliği" hiçbirini seçmez). Kanun numarasıyla
  adlandırma yalnızca kategorisi Kanun olan `mevzuat_<n>` için geçerlidir. Seçim,
  belge numarasıyla aynı tercih kuralıyla
  uygulanır: madde o belgede yoksa kapsam düşer ve not bunu söyler.
- Soru kelimeleri: yeni çerçeve kelimeleri, her biri tek başına bir soruyu
  kurtardığı için seçildi (demektir D03, kadar C02, en+az N02 ve N03, gereken
  C07); "sayılır", "fazla" ve "olabilir" denendi ve alınmadı.
- Semantik bölüm yalnızca boş bir yere ya da son gevşek (loose) sonucun yerine
  girer, kelime ve çekim eşleşmelerinin yerine hiç girmez; semantik arama
  kullanılamıyorsa eklenmez, boş yer yoksa sorgu embedding'e hiç gönderilmez. Önce
  üç yer denendi: C07'nin 9. sıradaki gevşek sonucunu düşürüyordu; tek yer aynı
  kazancı (hüküm) kayıpsız veriyor. Ayrı ve en son iki commit'tir, gerekirse geri
  alınabilir.
  Denenen ve alınmayanlar: aynı yerlere chunk keyword sonuçları (kazanç yalnızca
  gevşek OR eşleşmelerinden, N04'ün belgesi listeden düşüyordu), adlandırılmış
  hükümleri pencerelerden önce sıralamak, yalnız devam/kalan pencere bulan geçişten
  sonra gevşek geçiş.

**Ölçüm** (319 belgelik corpus, gerçek embedding modeli, 78 denetim sorusu, her
belgenin kendi başlığı, 267 cümle): kendi başlığıyla 1. sıra 262/319'dan 318/319'a
(kalan 189, başlığı 194'le yalnızca "İli"/"ili" harf büyüklüğünde ayrılıyor), ilk 10
319/319; `search_document_store` belge hit@1 53'ten 54/71'e. "<başlık> madde N"
taraması 99 yönetmelik maddesinde 1. sıra: tam başlıkla 99/99, kısa başlıkla 95/99
(kalan dördü "Özkaynaklarına İlişkin Yönetmelik" ve "Bağımsız Denetimi Yönetmelik":
başka başlıklarda da geçen kelimeler), bu taramada yanlış belgeye kapsam 0. Elle
denenen 51 kısa addan 31'i maddeyi 1. sırada veriyor, 17 ad hiçbir belge seçmiyor ve
adayları sayıyor (SYR, İSEDES, Likidite, Bilgi Sistemleri, Sermaye Yeterliliği ve Faiz
Oranı Riski Yönetmeliği, corpus'ta olmayan kanunlar), 3 rehberde madde yok. Bu
sayılar belgelerin kendi başlıklarından üretilen adları ölçer; müfettişin kullandığı
her kısa adı ölçmez. Bölüm aramasında hüküm hit@10 39/71'den 53/71'e (hit@1 25'ten 29'a), belge
hit@10 51'den 63/71'e. Kötüleşenler: başka bir belgenin tam başlığını alıntılayan 9
cümle biçimi `search_document_store`'da bir sıra aşağı indi (o belge artık önde;
cümle kabul ölçütü bu yüzden tutmadı ve değişiklik bu maliyetle alındı); "5411 sayılı
Kanun" kısa atfını içeren bir cümle Kanun'u öne alır (12 belgenin metninde geçiyor,
tarama cümlelerinde hiç yok, denenen iki cümlede kaynak belge 1. sıradan 2. sıraya indi);
başlığında "tanımı" geçen KOBİ kararları "KOBİ tanımı ve perakende kredi limiti"
sorgusunda 1. ve 2. sıradan 3. ve 4. sıraya indi. Semantik bölüm, bölüm aramasının
ortanca süresini 73'ten 123 ms'ye çıkardı. Konusu corpus'ta olmayan 7 sorudan 5'inde
son gevşek sonucun yerini bir semantik ipucu aldı: bu sorular önce de 10 gevşek sonuç
döndürüyordu, yani yanıltıcı ipucu sayısı değişmedi, ama biri artık embedding'den
geliyor ve uyarısıyla işaretli; bu bir kazanç değildir.

**Yükseltme notu.** Yeniden derleme gerekmez. MCP sözleşmesi yalnızca eklemedir:
`DocumentSearchItem.match_type` için `named`, `SectionItem.chunk_match`
(`semantic`); alan açıklamaları ve tool açıklamaları yeni davranışı anlatır.

### Değişti — arama sıralaması: çekimli kelimeler, karar tarihi, TASLAK/MÜLGA sınıfı (2026-11-15)

Bir denetimde bulunan beş sıralama sorunu düzeltildi. Hepsi yalnızca sıralamayı ve
cevap metnini değiştirir; corpus, şema, chunk ve embedding değişmedi.

**Müfettişin fark edeceği şeyler (kısa özet).**

- `search_document_store`: sorgudaki kelimelerin hepsini çekimli hâliyle taşıyan
  belge ("tutarı" yerine "tutarının") artık anahtar kelime eşleşmesi sayılıyor.
  "kredi kartı asgari ödeme tutarı" sorusunda tutarı belirleyen 26.09.2024
  tarihli ve 10970 sayılı Kurul Kararı 5. sıradan 2. sıraya çıktı; önünde aynı
  gün tarihli 1254 var, 2022 ve 2020 kararları onlardan sonra geliyor.
- %100'de (kalibrasyon tavanı) eşit görünen tarihli Kurul Kararları, kendi
  tuttukları sıralarda en yeniden eskiye diziliyor; aralarındaki tarihsiz bir
  kanun, yönetmelik veya rehber ve tam başlığı sorguda geçen karar sırasını
  koruyor, yeni bir karar tarihsiz bir metnin önüne geçebiliyor.
- BDDK kataloğunda Düzenleme Taslağı veya Mülga Düzenleme sınıfındaki belgeler,
  kendi bandının (strong, moderate, weak, keyword) diğer sonuçlarından sonra
  listeleniyor; `search_document_sections` aynı kuralı her geçişinde uyguluyor.
  Sınıf yalnızca katalog kategorisinden gelir: sınıfın olmaması metnin yürürlükte
  olduğunu göstermez.
- Sorguda geçen bir karar numarasını hiçbir kayıtlı belge taşımıyorsa
  (`15.07.2025 tarihli ve 11250 sayılı Kurul Kararı`) cevap bunu sonuçlardan önce
  söylüyor: numara bu corpus'ta kayıtlı değil; corpus bir seçki olduğu için bu,
  kararın var olmadığı anlamına gelmez.

**Ayrıntılar.**

- Çekime dayanıklı geçiş, katı ifadenin tek kelimelik terimlerini bölüm
  aramasının `fts_prefix_stem_query` kuralıyla genişletir ve yalnızca katı
  ifadenin bulmadığı chunk'ları arar (`fts_inflected`). Böyle bir sonuç RRF
  birleştirmesine, lexical boost'a ve FTS kapısına sayılır; `fts_exact` olmaz ve
  anahtar-kelime-yalnız listesine girmez. Gevşek OR geçişi, 696a9d1'deki gibi,
  katı geçiş bir şey bulamadığında her zaman çalışır; aynı belgeyi çekime
  dayanıklı geçiş de bulduysa çekimli eşleşme gevşek satırın yerine geçer ve
  çekimli belgeler gevşeklerden önce gelir. Lexical boost'un ölçeğini katı
  eşleşmeler, onlar yoksa bütün gevşek satırlar (yerine geçilenler dahil)
  belirler. Yalnızca başka bir çekimle eşleşen kelime, yazıldığı gibi eşleşen
  kelimenin yarısı sayılır: çekimli sonucun bu ölçekteki değeri (en çok 1)
  `_INFLECTED_LEXICAL_WEIGHT = 0.5` ile çarpılır ve yerine geçtiği gevşek satırın
  değerinin altına düşmez. 0.5 bir kalibrasyon değeridir: çekimli geçiş kapalı
  ağaca karşı 267 denetim cümlesinde ilk sıra 186/186 (ilk sekiz kelime) ve
  194/194 (cümlenin kendisi) kaldı; 1.0 ile ilk sekiz kelimede 182'ye düşüyordu.
- Tarih sırası yalnızca tavandaki (`relevance_clamped`) tarihli sonuçlara
  uygulanır: bu sonuçlar kendi tuttukları sıralara en yeniden eskiye yerleşir;
  aynı tarih iç skor sırasını korur, `DD.MM.YYYY` olmayan tarih tarihsiz sayılır.
  Tarihsiz sonuç, tam başlığı sorguda geçen karar (TASLAK/MÜLGA istisnasıyla aynı
  tanım) ve tavanın altındaki sonuç sırasını tam olarak korur. Sıra, sınırdan
  (`limit`) önce uygulanır.
- TASLAK/MÜLGA sırasının istisnaları: `fts_exact` ve karar numarası sonuçları;
  sorgu o sınıfı adlandırıyorsa ("taslak"/"taslağ", "mülga", "yürürlükten
  kaldır" ile başlayan kelime) o sınıfın bütün sonuçları; tam başlığı sorguda
  geçen belge; açık `category` argümanı. Bölüm aramasında ayrıca tam atıf
  sonuçları ve tek belgeyle sınırlı arama. Sınıf kuralının tek tanımı
  `bddk_mcp/store/doc_store.py` içindeki `catalog_status_class`;
  `document_status_notice` onu kullanır. Katı ve çekime dayanıklı bölüm
  geçişleri sırayı SQL'de uygular (`LIMIT` önce diğerlerini alır); gevşek geçiş
  aday havuzunun tamamını Python'da ayırır.

**Ölçüm** (319 belgelik corpus, gerçek embedding modeli, 78 denetim sorusu ve her
belgenin kendi başlığı): bölüm aramasında hüküm hit@10 38/71'den 39/71'e, belge
hit@10 49/71'den 51/71'e çıktı; `search_document_store` belge hit@1 52/71'den
53/71'e çıktı, hit@10 68/71'de kaldı; kendi başlığıyla 1. sıra 262/319'da, ilk
10 310/319'da, taslak/mülga belgelerde 16/18 kaldı. Kötüleşenler: kelimeleri
çekimli taşıyan belgelerin lexical boost aldığı "5411 sayılı Kanunun 54 üncü
maddesi" (5411 sayılı Kanun 2.'den 4.'ye) ve 91 numaralı kararın kendi başlık
araması (3.'den 4.'ye).

**Yükseltme notu.** Yeniden derleme gerekmez. MCP sözleşmesi yalnızca eklemedir:
yeni isteğe bağlı çıktı alanı `decision_numbers_not_stored`; tavandaki sonucun
satırı ve alan açıklamaları yeni sırayı anlatır.

### Güvenlik — MCP SDK log kayıtlarında istek içeriği (2026-11-14)

MCP sunucusunun güvenlik incelemesinde bulundu: `BDDK_TOOL_LOG_CONTENT` kapalıyken
de MCP SDK'nın kendi log kayıtları istek içeriği taşıyordu. Şemaya uymayan bir
istekte reddedilen değer (`input_value=...`, yani çağıranın sorgu metni olabilir),
kayıtlı olmayan bir tool çağrısında gönderilen ad ve taşıma hatalarında dosya
yollarını içeren tam traceback loglanıyordu.

- `bddk_mcp/core/logging_config.py`: `SdkLogPrivacyFilter`. İçerik loglaması
  kapalıyken `mcp.*` ve root logger kayıtlarında yalnızca sabit mesaj metni ve
  hata türü kalır; `BDDK_TOOL_LOG_CONTENT` açıkken davranış değişmez.
- `docs/DEPLOYMENT.md`: bu davranış ve eşzamanlılık sınırının çağıranlar arasında
  paylaştırılmadığı (tek istemci bütün slotları doldurabilir) yazıldı.

**Doğrulama.** İşaretli bir metin taşıyan bozuk istekler üretim (JSON) log
ayarında gönderildi: düzeltmeden önce işaret logda bulundu, sonra bulunmadı.
Aynı incelemede kimlik doğrulamayı yol varyasyonlarıyla atlatma, toplu JSON-RPC
isteği, aşırı iç içe JSON, istemciye hata sızıntısı, HTTP istek kaçakçılığı
biçimleri, paketteki düzenli ifadelerin kötü niyetli girdiyle süresi ve tam
corpus üzerinde 32/64 paralel arama denendi; başka açık bulunmadı. Bağımlılıkların
bilinen açık taraması (`pip-audit`) çalıştırılamadı; gerçek bir kimlik sağlayıcı,
canlı BDDK ve Docker imajı denenmedi.

### Değişti — üçüncü bakım turu: 14 aracın gerçek corpus ile denenmesi ve düzeltmeler (2026-11-14)

Önceki turun birleştirilmiş hâli (PR #197) üzerinde üçüncü tur. Bu kez 14 aracın
hepsi gerçek sunucu nesnesi üzerinden, tam corpus ve gerçek embedding modeliyle,
gerçek kullanıma benzer sorularla denendi; çıkan hatalar düzeltildi.

**Müfettişin fark edeceği şeyler (kısa özet).**

- Aylık bülten tabloları: önceki tur beş geçerli tabloyu (12, 13, 15, 16, 17)
  yanlışlıkla "geçici olarak kullanılamıyor" hatasına çevirmişti; bunlar yine
  çalışıyor. Sütunlar BDDK'nın kendi başlıklarıyla yazılıyor. Haftalık araçlar
  hangi dönemi ve hangi birimi gösterdiklerini söylüyor.
- Madde başlıkları artık maddenin içinde: bir madde başlık satırından başlıyor ve
  başlık o maddenin başlığı. Uzun hükümler sözcüğün ortasında değil, bir
  paragraf veya satır sonunda bitiyor. Ekler, tırnak içine alınmış maddeler ve
  numaralı rehber paragrafları artık kendi satırlarını taşıyor.
- `search_document_store` istenen sayıda sonuç döndürüyor; önceden sessizce
  kısalan liste artık kısalmıyor. Sorguda geçen her kelimeyi içeren belge,
  anlamsal skoru olmasa bile "anahtar kelime eşleşmesi" olarak listeleniyor.
  Türkçe harf olmadan yazılan ya da bağırarak (büyük harfle) yazılan sorular da
  aranıyor.
- Katalog araması (`search_bddk_regulations`) Türkçe harfleri, büyük harfleri ve
  çekimleri tanıyor, tam kelime eşleştiriyor ve aranan belgeyi başa koyuyor.
- Bölüm araması soru kalıplarını ("kaç", "nedir", "nasıl") aranan kelime saymıyor
  ve hangi kelimeleri aramadığını söylüyor.
- `get_bddk_document` uyarıları, belgenin kendi metninden önce yazıyor; kayıtlı
  olmayan ekler açıkça bildiriliyor.
- Sunucu bir soğuk makinede açılırken artık 45 saniyede vazgeçmiyor (başlangıç süresi bir ayar, varsayılanı 180 saniye); corpus
  dosyasının bu kodla uyumlu olup olmadığını `bddk-mcp info` söylüyor ve düz
  `bddk-mcp build` eski dosyayı kendisi yeniliyor.

**Önceki turun iki hatası.** Bu turda düzeltilen onaylanmış bulgulardan ikisi,
önceki turun (PR #197) kendi eklediği hatalardı: (1) `get_bddk_monthly` içine
konan katı satır denetimi beş geçerli aylık tabloyu (12, 13, 15, 16, 17) yanlış
bir "geçici olarak kullanılamıyor" hatasına çeviriyordu; (2) belge belirtilmeden
sorguda geçen bir bölüm göndermesi ("madde 9"), cevapta "uygulanmadı" yazmasına
rağmen sonuçları bölüm türüne göre yine süzüyordu.

**Nasıl yapıldı.** 14 araç 14 senaryo ailesiyle denendi (kredi, sermaye, likidite,
bilgi teknolojisi, yönetişim, Kurul Kararları, standart ve rehberler, okuma
araçları, katalog, canlı BDDK araçları, dayanıklılık, araçlar arası tutarlılık,
doğal dil ile arama, asistanın araç açıklamalarını nasıl gördüğü); #197 ile
birleşen değişiklik 8 alanda yeniden denetlendi; 7 kapsam raporu yazıldı. Çıkan
155 bulgunun her biri onu çürütmeye çalışan ayrı bir doğrulayıcıya verildi: 110
doğrulandı, 36 yineleme, 7 tasarım gereği davranış, 2 çürütüldü. Uygulama, her
biri kendi çalışma ağacında ve izin verilen dosya listesiyle yapılan 12 iz ile
yürüdü; her iz bağımsız olarak incelendi ve değişen dosyalar, silinen testler
ve tam test paketi açısından kapıdan geçirildi.

**Yükseltme notu.**

- Düz `bddk-mcp build` çalıştırın. Bu turdan önce üretilmiş bir corpus dosyasında
  derleme parmak izi yoktur; `build` bunu görür ve her belgeyi seed'den yeniden
  yazar. Vektörler seed önbelleğinden gelir, hiçbir şey yeniden gömülmez.
  `bddk-mcp info` dosyanın güncel olup olmadığını söyler. Önceki turun
  "yeni dosya üretin ve eskisinin yerine koyun" adımı artık gerekmez. Bu turun
  başında üretilmiş bir corpus dosyası bir kez eski ayrıştırıcı ve chunk parmak
  izi bildirir; düz `bddk-mcp build` onu seed önbelleğinden yeniden yazar.
- Bir corpus dosyasını elle değiştirirseniz eski `<dosya>-wal` ve `<dosya>-shm`
  dosyalarını da kaldırın. Değiştirilen dosyanın yanında kalmış, boş olmayan bir
  `-wal` artık açılışta reddedilir (yazıcı ve okuyucu).
- Yeni ayar `BDDK_SEMANTIC_STARTUP_TIMEOUT_SECONDS` (varsayılan 180, aralık
  1–900; önceden sabit 45 saniyeydi).
- Kalite politikası `markdown-quality-assessment-v9` (319 seed belgesinin hepsi
  temiz kalır).
- MCP sözleşmesi yalnızca eklemedir: yeni isteğe bağlı çıktı alanları var; araç
  eklenmedi, yeniden adlandırılmadı, kaldırılmadı; hiçbir argüman kaldırılmadı.
  İstemcinin fark edebileceği davranışlar: `search_document_store` istenen
  sınıra kadar sonuç döndürür ve anahtar kelime eşleşmelerini (`match_type`
  `fts`, `decision_number`) listeler, gerektiğinde "Searched as" yazar;
  varsayılan bölüm araması `govde` satırlarını da arar ve tür etiketi yazar;
  başlıklı madde bölümleri artık başlık satırıyla başlar, bu yüzden başlıklı
  maddelerin `start_char` ve içerik özetleri değişti, bölüm ve chunk sayıları da
  değişti (istemcinin eski içerik özetiyle sakladığı alıntılar artık eşleşmez);
  sunucu talimatının 7. kuralı `match_strength` `keyword` sonuçlarını üç türle
  anlatır (`fts_exact`: sorgudaki hukuki atıfı chunk taşıyor; `fts`: her sorgu
  kelimesi chunk'ta ya da belge başlığında geçiyor; `decision_number`: sorgudaki
  karar numarasını taşıyan belge);
  `get_document_section` ve `search_document_sections` kayıtlı olmayan açık bir
  `document_id` için `NOT_FOUND` döner; `get_bddk_monthly` BDDK'nın kendi sütun
  başlıklarını yazar; haftalık araçlar kapsanan dönemi ve birimi yazar ve istenen
  pencereye göre keser.

Aylık ve haftalık bülten araçları:

- `get_bddk_monthly`: değer sütunları BDDK'nın kendi `colNames` alanından gelir
  ve her sütun kendi başlığı altında yazılır. Vade ya da büyüklük dilimi
  sütunlarını `TP / YP / Toplam` başlıkları altında yazıp gerçek toplamı atan
  altı tablo düzeldi; tek sütunlu tablolar (sermaye yeterliliği, oranlar) yine
  satır olarak çıkar; BDDK'nın döndürdüğü tablo başlığı tablo numarasının yanında
  yazılır ve BDDK'nın tablo dipnotu basılır.
- Tool açıklamasındaki tablo anahtarı, canlı 17 tablo başlığından üretilir; elle
  yazılmış anahtar, yedi örnekten altısında yanlış tabloyu adlandırıyordu.
- Cevabın şekli anlaşılamıyorsa hata yeniden denenemez (önceki turda yeniden
  denenebilir üst akış hatasıydı). BDDK'nın kendi "bu tablo sunulmuyor" cevabı
  (örneğin USD görünümü yok) BDDK'nın cümlesiyle bir ret olarak bildirilir; BDDK'nın
  döndürdüğü başka bir hata mesajı yeniden denenebilir üst akış hatasında
  alıntılanır.
- Haftalık bülten, trend, karşılaştırma ve anlık görüntü: metrik anahtarı
  BDDK'nın satır etiketlerinden üretilir (1.0.10 ticari kredi diye anlatılıyordu;
  taksitsiz kart satırıdır). BDDK istenen pencereyi yok sayıp yaklaşık 13 haftalık
  gözlem verir: seri istenen gün sayısına göre kesilir, kapsanan dönem, gözlem
  sayısı ve birim yazılır, BDDK'nın verdiğinden uzun bir pencere karşılanmamış
  diye bildirilir. Bilinmeyen metrik numarası `INVALID_INPUT` döner. Anlık görüntü
  yalnızca Krediler tablosudur; tarihini ve birimini yazar. Haftalık araçlar tek
  bir sayı biçimi kullanır (1,234.50) ve bunu belirtir.
- `get_regulatory_digest`: karar sayısı yerel katalogun sayısı olarak, en yeni
  karar tarihiyle birlikte yazılır; katalog dönemi kapsamıyorsa özet bunu söyler.
  Duyurular en yeniden başlar. `search_bddk_institutions`: dijital banka işareti
  korunur, boş "()" görünmez.

Bölüm ayrıştırıcısı ve bir bölümün şimdi içerdikleri:

- Bir madde başlık satırında başlar ve başlık o bölümün başlığıdır; madde
  satırında değişiklik notu, Markdown işareti ya da maddenin ilk cümlesi
  (Bankacılık Kanunu biçimi) olduğunda da böyledir (84 belgede 2.129 başlıklı
  madde). Başlık hiçbir zaman bir önceki maddenin içinde kalmaz. İki satıra sarılan
  başlıklar ve adlı bir başlığın altındaki başlıklar, bütün seed'de hatalı başlık
  üretmeyen kural olduğu yerde desteklenir.
- Kayıtlı pencereden uzun bir hüküm (en çok 20.000 karakter) bir paragraf sonunda,
  satır sonunda ya da boşlukta biter, sözcüğün ortasında bitmez. Kısaltma notu
  gerçek pencere ve hüküm uzunluklarını yazar.
- Bir Markdown tablo satırı hiçbir zaman sızmış başlık sanılıp bölümden atılmaz
  (`mevzuat_18991` geçici madde 1 faiz satırlarını, 1240 fıkra 3 son satırını geri
  aldı). 44 yönetmeliğin sonundaki değişiklik geçmişi tablosu artık son maddenin
  parçası değildir; son maddeden sonraki değişiklik dipnotları o maddenin fıkra
  satırı sayılmaz.
- Ek başlıkları: `EK: 1` ve `EK-1 BAŞLIK` biçimleri ek başlığıdır
  (`mevzuat_18990` kaldıraç oranı tabloları artık ek 1 ve ek 2; 946 numaralı
  belgenin iki eki paragraf 163'ten sonra gelir). Metin içindeki başlık
  yinelemeleri satır oluşturmaz. Kendi satırında başlığı olmayan ek, altında
  basılı başlığı alır (bir formun muhatap satırını almaz). Numarasız bir `Ek: …`
  satırı kendinden önceki hükmü kapatır.
- Yalnızca başka bir metni alıntılayan `MADDE N` satırları olan belge madde satırı
  üretmez: Genelge 2023/1 (1171) artık alıntılanan yönetmeliğin madde 13'ü altında
  kayıtlı değildir.
- Bir fıkra ya da bent satırı, içinde bulunduğu hükmün kayıtlı penceresinde biter
  (`mevzuat_21192` ek 2 fıkra 2 hükmün 8.500 karakter ötesine taşıyordu).
- Numaralı rehber gövdeleri: Kredi Tahsis ve İzleme Rehberi'nin (1041) 261 basılı
  paragrafı vardır ve ondalık bölüm başlıkları ayırıcıdır; 947, 949 ve 934
  numaralı belgelerde paragraflar adreslenebilir; 951 eke kadar ayrışır; 11165
  sayılı kararın (1285) sektör alt başlıkları başlıktır. Kaynağın kendi baskı
  hataları (949'da 57 eksik, 60 iki kez) iki "60"ı da adreslenemez bırakır.
- Hiçbir bölüme ait olmayan altyazı satırları, kendilerini izleyen bölümün
  chunk'ına katılır; yalnızca başlıktan ya da altyazıdan oluşan chunk kalmadı. Bu
  yüzden bir chunk, bağlı olduğu bölümün `start_char` değerinden önce başlayabilir.
- Sayılar: bölüm 8.556 → 9.029, chunk 13.721 → 12.091 (319 belge).

Bölüm araması ve alıntı kontrolü:

- Sorgudan okunan bölüm türü ya da göndermesi, yalnızca belge belirlenmişse
  aramayı daraltır; açıkça verilen argüman yine kesin süzgeçtir. Belge
  belirlenmeden verilen gönderme uygulanmaz ve cevap bunu yazar (önceki turun
  hatası).
- Göndermeler: "md." madde demektir; sıra sayısının hâl ekleri (maddenin, maddede,
  maddeye) ayrışır, sayı belge numarası olmaz; ilke ve paragraf için sıra sayısı
  biçimleri, harfli paragraflar (21A), ek göndermeleri (EK-2, 2 numaralı ek) ve
  `kgk_`/`rg_` kimlikleri tanınır; tutarlar, oranlar ve yüzdeler hiçbir zaman belge
  numarası sayılmaz. Belge numarası olarak yalnızca ilk aday dikkate alınır ve
  aday, kapsamlı geçişte sorgu metninden çıkarılır; her not hangi aday için
  yazıldığını söyler.
- Kayıtlı olmayan açık bir `document_id`, iki bölüm aracında da `NOT_FOUND` döner.
- Varsayılan bölüm araması her `govde` satırını arar ve türünü yazar
  (`SectionItem.govde_kind`): madde yapısı olmayan belgenin tam metin penceresi,
  uzun bir hükmün devamı, ekleri olan bir Kurul Kararının karar metni, yalnızca ek
  ya da paragraflardan oluşan belgenin gövde metni, artık metin. Uzun bir ekin ilk
  20.000 karakterinden sonrası önceden aranamıyordu.
- Soru ve çerçeve sözcükleri (Türkçe harfle ya da harfsiz yazılsın) zorunlu kelime
  sayılmaz; cevap hangi kelimelerin aranmadığını söyler
  (`query_words_not_searched`). "yüzde N" ve "%N" aynı rakamdır; yumuşak tire ve
  sıfır genişlikli karakterler yok sayılır. Çekim toleranslı geçişte kısa
  sözcükler ön ek sayılır, beş karakterden uzun köklerde bilinen bir Türkçe ek
  (aorist dahil) atılır; zayıf bir kök eşleşmesi gevşek geçişi engellemez, gevşek
  sonuçlar kök eşleşmelerinin arkasına eklenir.
- Arama alıntısı bir bölümün içinden alınmışsa kendi aralığını yazar ve öyle
  işaretlenir; sorgu sözcüklerinin çoğunu kapsayan pencere seçilir ve sözcük
  başında başlar. Kayıtlı pencereden uzun bir hüküm, gerçek kayıtlı uzunluğu
  (satırın aralığı, sabit bir sayı değil) ve gerçek hüküm uzunluğunu yazar ve
  hükmün tamamının ve pencerenin ötesinin hangi `get_bddk_document` sayfalarında
  olduğunu söyler; devam satırları aynı rakamları taşır.
- Harfli göndermeler kaynağın bastığı gibi yazılır (madde 66/A, paragraf 21A;
  `SectionItem.display_section_ref`; saklanan biçim ve argüman değeri aynıdır).
  Bir rehberin bent ve fıkra satırları üst paragraf ya da ilkelerini ("Parent:")
  yazar. Sorgudaki denetim karakterleri ham olarak yankılanmaz. Başlık süzgecinde
  düz ve tipografik kesme işareti aynıdır.
- Alıntı kontrolü: durum anlamı değişmedi, kontrol harfi harfine kalır. Yeni
  tanılar: alıntı kayıtlı metinden yalnızca boşluk ya da satır sonu, tipografik
  kesme ya da tırnak, yıldız ya da alt çizgi işareti ya da yumuşak tire ile
  ayrılıyorsa ve tam bir yerde eşleşiyorsa kayıtlı karakterler ve konumları verilir;
  belirsiz alıntı geçtiği yerleri sıralar; ardışık birkaç metin penceresinden
  birinde bulunmayan alıntı (pencere türü ne olursa olsun) `unavailable` olur,
  komşu satırlar adlandırılır ve alıntı sınırı aşıyorsa pencereler arası konum
  yazılır (`quotation_reference_window`). Bu kural artık yalnızca kısaltılmış
  hükümlere bağlı değildir.
- `govde` satırlarının yer tutucu başlığı artık dizine girmez; bu, yeniden
  üretilmiş corpus dosyasında geçerlidir (düz `bddk-mcp build` dosyayı yeniler). "gövde" ve "dipnot" yer tutucu
  sözcükleriyle başlık süzgeci artık `govde` satırlarını seçmez;
  `section_type=govde` desteklenen süzgeçtir.

Anlamsal arama (`search_document_store`):

- Skor boşluğu kesimi kaldırıldı: en üst sonuçtan 0,051'den fazla düşük bir
  sonuç sessizce atılıyordu; bu yüzden 40 alan içi kalibrasyon sorusunun 38'i
  istenenden az sonuç veriyordu ve tek bir öne çıkarılmış chunk, yönetmelikleri
  gizliyordu. Önceden dönen sonuçlar yerinde kalır, yeni giren sonuçlar arkadan
  gelir.
- Sıra: güçlü ve orta sonuçlar; sonra anahtar kelime eşleşmeleri; sonra aracın
  kendi "zayıf" dediği sonuçlar. Sorgudaki her kelimeyi içeren ama anlamsal
  sonucu olmayan belge (belge başına çekilir) anahtar kelime eşleşmesi olarak
  listelenir (`match_type` `fts`); "SYR", "pandemi", "deprem" ve "5411" artık
  "sonuç yok" ya da iki sonuç vermez. Yalnızca bir karar numarası içeren sorgu o
  kararı ilk sıraya koyar (`match_type` `decision_number`). "Hukuki atıf üzerinden
  anahtar kelime eşleşmesi" etiketi yalnızca chunk o atfı taşıyorsa verilir;
  aynı türden başka bir numarayı taşıyan sonuç bunu söyler.
- Sorgu, anahtar kelime tarafının zaten yaptığı gibi embedding için de
  normalleştirilir: bağırarak yazılan cümle küçük harfe çevrilir; Türkçe harf
  olmadan yazılan sorguda, corpus sözlüğünde belirsiz olmayan sözcüklere harfleri
  geri verilir; kısaltmalar ve kısa başlıklar ("TFRS 9", "MADDE 5") yazıldığı gibi
  kalır. Aranan metin yazılandan farklıysa cevap "Searched as" ile söyler.
- `bddk_mcp/store/search_glossary.py`: corpus'un kendisinin açılımıyla birlikte
  bastığı 17 kısaltmanın gözden geçirilmiş sözlüğü (LKO, NSFR, İSEDES, BKZ ...);
  kullanılan açılım cevapta yazılır. Her girdi en çok üç saklı belgeyi kanıt
  gösterir ve `tests/test_search_glossary.py` bunları seed'e karşı denetler.
  Corpus'ta açılımıyla basılmayan kısaltma listeye alınmaz.
- Bir fıkra ya da bent sonucu üst bölümünü adlandırır ve işaretçisi tam bir
  bölümü açar; devam, gövde metni ve karar metni chunk'ları bölüm araçlarının
  etiketlerini taşır. Kalibrasyon tavanındaki bir relevance kesin "100%" diye
  gösterilmez: sonuç "relevance at the calibration ceiling (100%); tied hits are
  ordered by the internal score" diye işaretlenir (`relevance_clamped`), çünkü
  tavanda birçok sonuç eşit görünür ve aralarındaki sırayı iç skor belirler.
- Ölçüm (gerçek model, `limit` 10, yeni corpus): 40 alan içi kalibrasyon sorusunda
  beklenen belge ilk sırada ya da ilk beşte 33/38 → 33/39; 45 tanınmış-belge
  sorusunda 23/38 → 25/40; aynı sorular Türkçe harfsiz yazıldığında 17/30 → 25/39;
  alan içi sorularda önceki sonuçların sırası 40/40 korundu; 30 sorudan oluşan
  bir kümedeki 18 gerçek hukuki atıf sonucunun hepsi yerini korudu ya da yükseldi.
  Kalibrasyon yeniden ölçüldü (101 soru, `scripts/calibrate_relevance.py`): alan içi
  40/40 güçlü; İngilizce 6/6 zayıf; alan yakını 3 güçlü, 3 orta, 4 zayıf; alan dışı 0
  güçlü, 0 orta, 26 zayıf, 14 sonuçsuz; anlamsız 5/5 zayıf. Sabitler (taban 0,82,
  tavan 0,96, ham cosine eşiği 0,80) değişmedi. Ayrıntı:
  [Document Quality](docs/DOCUMENT_QUALITY.md#displayed-search-relevance).

Katalog araması (`search_bddk_regulations`):

- Başlıklar ve sorgu, bölüm aramasının normalleştiricisiyle katlanır: harfsiz
  (ASCII), büyük harfli ve birleşik noktalı yazım, Türkçe yazımın bulduğunu bulur.
  319 katalog başlığının her biri sorgu olarak kullanıldığında kayıt dört
  yazımda da (yazıldığı gibi, ASCII, Türkçe büyük harf, ASCII "I" ile büyük harf)
  287 kez ilk sonuçtur; önceki sürümde yazıldığı gibi 278, ASCII 17, Türkçe büyük
  harf 278, ASCII "I" ile büyük harf 8 idi.
- Sorgu kelimesi bütün bir başlık kelimesiyle ya da aynı kökün çekimiyle eşleşir,
  alt dizeyle eşleşmez: "faiz" artık "Faizsiz", "kar" artık her "Kararı" getirmez.
  Çekim kuralı üç harfli köklerden başlayan isim çekim kalıbıdır (çoğul, iyelik,
  tamlayıcı ekleri ve kaynaştırma harfleriyle hâl ekleri) ve "/" ya da "." ile
  birleşik kelimeleri ayırır; kataloğun her kelime çifti sonuna göre gözden
  geçirildi; "gerekçe" ve "mali" daha kısa bir kökün çekimi sayılmaz. 2.207
  başlık-kelimesi sorgusunda öncekine göre aynı kökün gerçek bir çekimi
  kaybedilmedi.
- Sayı, karar numarası, `mevzuat_`/`bddk_` kimliğinin numarası ya da baştaki
  "<n> sayılı" ile eşleşir: "5411" Bankacılık Kanunu'nu ilk sıraya koyar.
- Sıralama: numara eşleşmesi, tam başlık, sorgu kapsama oranı, tam eşleşmeler,
  tür, yürürlükteki metin (taslak ve mülgadan önce), başlık tarafı kapsama oranı
  (tam kesir; tür kelimesinden önceki "Kurul" ve baştaki atıf hariç), ifadenin
  başlıktaki konumu, sonra en yeni karar tarihi. "kredilerin sınıflandırılması" ve
  "sermaye yeterliliği" kendi yönetmeliklerini ilk sıraya koyar.
- `category` argümanı BDDK sitesindeki bölümdür; cevap, başka bölümlerde bulunan
  eşleşmeleri adlandırır. Sonuç sayfasının ötesine istek yapılırsa bu söylenir. Bir
  karar numarası `document_id` olarak verilirse onu taşıyan belge adlandırılır;
  bir Resmî Gazete kimliği artık Kurul Kararı diye etiketlenmez.

`get_bddk_document` ve `get_document_section`:

- Araç tarafından yazılan her uyarı ve bildirim, metnin altta kayıtlı içerik
  olduğunu söyleyen cümleden önce basılır; o cümleden sonra yalnızca kayıtlı metin
  gelir. Hukuki uygulanabilirlik bildirimi önceden metnin arkasına ekleniyordu.
- Sayfa kesme uyarıları iki kenar için de kesin işaretlere dayanır: bir tablo
  satırının ya da önceki sayfada başlamış bir formülün ortasında başlayan sayfa
  bunu söyler ve o sayfayı adlandırır; böyle bir yerde biten sayfa sonraki sayfayı
  adlandırır; sayfa kenarındaki eksiksiz bir satır kesik sayılmaz. "Hangi kenar
  olduğu söylenemiyor" uyarısı kalktı.
- On beş yönetmelik eklerinin yalnızca bağlantı metnini saklar. `get_bddk_document`
  ve bir ek için `get_document_section`, eklerin bu corpus'ta kayıtlı olmadığını
  ve kaynakta bakılması gerektiğini artık söyler (kayıtlı metinden türetilir;
  seed ya da etiket değişikliği yoktur).
- `bddk-mcp sync`, gövdesi değişmemiş kayıtlı bir belgede değişen katalog
  sınıfını, başlığı, kaynağı ve karar alanlarını belgeye taşır: BDDK'nın "Mülga
  Düzenleme"ye aldığı bir metin her araçta aynı işareti alır. Gövde, özet, bölümler
  ve indirme tarihi değişmez.

Corpus yaşam döngüsü ve derleme parmak izi:

- Yedek dosyalar: bir `-wal` dosyası, yanında değiştirilmiş bir corpus dosyasının
  durduğu bir yerde boş değilse açılışta (okuyucu ve yazıcı) reddedilir; dosyaya
  dokunulmaz ve mesaj kalan dosyayı adlandırır. Önceden SQLite bunu yeni dosyanın
  üstüne sessizce uyguluyordu. Kendi `-wal` dosyasıyla duran WAL biçimli bir dosya
  (çökme sonrası kurtarma) normal açılır.
- Yazıcı, yalnızca anahtar/değer biçiminde bir `meta` tablosu olan yabancı bir
  SQLite dosyasını (`schema_version` yoksa ve corpus'a ait olmayan tablolar varsa)
  reddeder. Okunamayan bir dosya `info`, `export` ve `serve` için iz yerine
  "corpus okunamıyor" mesajı verir. Başka bir modelle gömülmüş corpus için
  silinip yeniden kurulması söylenir; düz `build` bunu değiştiremez.
- `BDDK_SEMANTIC_STARTUP_TIMEOUT_SECONDS`: ilk model yüklemesi ve deneme araması
  için başlangıç süresi bir ayardır (varsayılan 180, aralık 1–900). Soğuk bir
  makine 45 saniyeyi aşıyor ve sunucu açılmayı reddediyordu. Süre dolduğunda hata
  ayarın adını söyler.
- `bddk-mcp info` ve hazırlık denetimi, kategori başına kayıtlı sync hatalarını
  (`sync failures:`) ve derleme parmak izini (`build fingerprint:`) yazar.
- Derleme parmak izi (`meta` tablosunda `build_fingerprint` anahtarı; şema
  değişmedi): seed meta verisinin, bölüm ayrıştırıcı kaynağının (bölüm satırlarının
  indeks sütunlarını türeten kod dahil), chunk'lama kodunun ve embedding
  ayarlarının özetleri. `build`, seed, ayrıştırıcı ya da chunk'layıcı bölümü
  farklı olan ya da parmak izi olmayan mevcut dosyadaki her belgeyi yeniden yazar
  (chunk metni değişmediği yerde vektörler seed önbelleğinden gelir); parmak izi,
  bütün belgeler başarıyla yazıldıktan sonra son adım olarak kaydedilir. Başka
  embedding ayarlarıyla (model revizyonu, pasaj öneki, önek ayracı ya da vektör
  türü) gömülmüş bir dosyayı `build` reddeder ve dosyanın silinip `bddk-mcp build
  --force` çalıştırılmasını söyler; seed önbelleği bu değişikliği göremez.
  `info` ve sunucu başlangıç günlüğü dosyanın güncel, eski ya da parmak izinden
  önce üretilmiş olduğunu söyler; eski dosya bir uyarıdır, hazırlık hatası değildir.
  Seed'den kaldırılmış belgeler dosyada kalır ve yeni dosya gerektirir.

Canlı edinme ve kalite politikası v9:

- HTML sayfaları: tek bir rastlantısal geçerli UTF-8 çifti olan windows-1254 sayfa
  (KOBİ’leri) UTF-8 sanılıp çifti bozuluyordu. UTF-8 onarımı yalnızca geçerli çok
  baytlı karakterler onarılan baytlardan çoksa kabul edilir; bildirilmiş tek
  baytlık Türkçe küme daha sıkı sayıma tabidir; Türkçe bir sayfadaki Batı etiketi
  (latin-1, cp1252, iso-8859-15) windows-1254 olarak okunur.
- Tablolar: kapanmamış `thead`/`tbody` ya da sarmalayıcı öğe altındaki tablo
  satırları yine yazılır; 100'ü aşan `rowspan` sonraki satırları bir sütun
  kaydırıyordu, artık kalan satır sayısına sıkıştırılır (`colspan` için sınır 100
  kalır); bir hücrenin bekleyen `rowspan` kayıtları yazılmadan önce sınırlanır.
- "Metnin kaynaktan alındığı tarih" bir indirmenin tarihidir: elle yama
  (`scripts/patch_doc.py`) ve önbellekteki PDF baytlarından yeniden çıkarma bunu
  korur; yama zamanı `extracted_at` olarak kaydedilir.
- Kalite politikası `markdown-quality-assessment-v9`: yanlış tek baytlık kod
  sayfasıyla çözülmüş metin mojibake sayılır (bir harfin yanında `ý þ ð Ý Þ Ð`
  işaretleri); 319 seed belgesinin hepsi temiz kalır. Gözden geçirilmiş antet
  onarımı, dört sözcükten biri bulunduğunda çalışır. Tarama raporu işaret varken
  "tüm sinyaller temiz" demez; `scan_document_quality.py --md-dir`, üretemeyeceği
  `--fail-on` adlarını 2 koduyla reddeder.
- `alg` üyesi olmayan JWK'ler için anahtar türü ve eğri denetiminin, olmadan
  başarısız olan doğrudan testleri var; HTTP güvenlik katmanındaki yeniden
  oynatılan `receive` yorumu artık yalnızca kodun yaptığını söyler: sonraki
  `receive()` çağrıları özgün `receive`'e verilir, dinleyen bir alt katman
  (örneğin `StreamingResponse`) istemcinin bağlantıyı kapattığını görebilir; çalışan
  bir JSON `/mcp` çağrısı iptal edilmez ve eş zamanlılık yuvası erken serbest
  kalmaz.

Depo ve CI:

- Dependabot, Docker temel imajının Python sürümünün major ve minor yükseltmelerini
  yok sayar (proje 3.12 ve 3.13'ü destekler; imajı kuran bir iş olmadığı için 3.15
  yükseltmesi yeşil kontrol gösteriyordu). Yama güncellemeleri gelmeye devam eder.
- CI, Dockerfile'ın sabitlediği `uv` sürümünü (0.12.3) kullanır; hygiene denetimi
  bu ikisi ya da Dockerfile ile yapılandırmadaki embedding modeli revizyonu birbirinden
  ayrılırsa başarısız olur.
- Yeni CI işi `image-smoke`: imajı kurar, kapsayıcıyı başlatır, hazır olmasını
  bekler, 14 araç adını denetler ve MCP uç noktasından bir araç çağrısı yapar.
  İlk çalışması `870a49a` üzerinde başarılı oldu (imaj çalıştırıcıda kuruldu,
  kapsayıcı başladı, hazır olma durumuna ulaşıldı, 14 araç adı eşleşti ve bir
  araç çağrısı cevaplandı; önbelleksiz yaklaşık 9 dakika).

Seed verisi:

- Bölüm ayrıştırıcısı bölüm sınırlarını taşıdığı ve altyazı satırlarını bir sonraki
  chunk'a kattığı için 108 belgenin chunk metni değişti. Vektörleri sabitlenmiş
  `intfloat/multilingual-e5-base` revizyonuyla geçici corpus dosyalarında yeniden
  gömüldü ve `seed_data/embeddings/` içine aktarıldı. Bu seed'den bir `build`
  hiçbir şey gömmez ve `export` seed dosyalarını bayt bayt geri verir.
- Daha önce düz `http://` olan ve eski arama sözcükleri taşıyan 47 `source_url`,
  belgenin kendi numarası, türü ve serisinden türetilmiş kanonik `https://`
  mevzuat.gov.tr adresine çevrildi (diğer kayıtların zaten kullandığı biçim).
  Metin, özet ve vektörler değişmedi. `mevzuat_20145885` türetilemediği için
  olduğu gibi bırakıldı. Bu adresler geliştirme ortamından açılamadı.

**Birleştirilmiş turun çapraz incelemesi.** Birleştirilmiş bütünün bağımsız bir
incelemesi, araçların birbiriyle çeliştiği yerler buldu; hepsi düzeltildi.

- `search_document_store`, anahtar kelime aşamasında `md. 9`, `md 9` ve `m. 9`
  yazımlarını madde 9 olarak okur; bölüm aracı bunu zaten yapıyordu.
- "<n> sayılı karar" için tek ortak kural var: bölüm aracı artık aramayı 1043
  numaralı saklı belgeye daraltmaz; diğer araçlar da 1043 sayılı kararı döndürür.
- Anahtar kelime etiketi ve sunucu talimatı doğruyu söyler: sorgudaki sözcükler
  ayrı ayrı geçiyor; ifadenin ya da rakamın geçtiği söylenmiyor. Yüzde ve harfli
  gönderme tek parça olarak denetlenir; yalnızca bir tarihte "12" geçen belge
  "%12" için artık anahtar kelime eşleşmesi sayılmaz.
- `search_document_sections`, bağlantı metninden başka bir şey saklamayan bir
  belgede ek istendiğinde "ekler kayıtlı değil" notunu verir.
- Derleme parmak izi artık başlık birleştirme (altyazı) kurallarını ve bölüm
  göndermesinin saklanan biçimini de kapsar; parmak izine girmeyen, saklanan
  satırlara karar veren bir işlev olduğunda başarısız olan bir test eklendi.
- Katalog araması, sorgudaki bölüm göndermesini başlık sözcüklerinden çıkarır ve
  bunu yazar; bölüm aracının yazdığı ipucu böylece işe yarar.
- Sözlük kısaltması yalnızca büyük harfle yazıldığında genişletilir: Türkçe
  "bkz." artık BKZ diye okunmaz.
- Üst işaretçiler, üst gönderme tekrar ettiğinde `start_char` taşır; adı geçenden
  başka bir maddenin altındaki isabet bunu söyler; `get_document_section`'a
  verilen karar numarası onu taşıyan belgeyi adlandırır; üretilen araç
  açıklamalarının girintisi temizlendi.

Doğrulama (2026-11-14; hepsini bakımcı birleştirilmiş baş üzerinde çalıştırdı):

- `uv run pytest tests/ -m "not gpu" -q`: 2699 geçti, 2 seçilmedi (`gpu` işareti).
  `main` üzerinde aynı komut 2216 geçti.
- Gerçek tokenizer testi (`tests/test_verbatim_documents.py`, model önbelleğiyle):
  968 geçti.
- `ruff check`, `ruff format --check`, `scripts/check_repository_hygiene.py` ve
  `uv lock --check`: geçti.
- Gerçek tokenizer ile seed'den `bddk-mcp build`: 319 belge, 9.029 bölüm, 12.091
  chunk (0 gömüldü, 12.091'i seed önbelleğinden). Bu turdan önce 8.556 bölüm ve
  13.721 chunk idi. Derleme ve dışa aktarma turu son baş üzerinde tekrarlandı ve
  aynı sonucu verdi (319 belge, 9.029 bölüm, 12.091 chunk, 0 gömüldü; dışa aktarma
  bayt bayt aynı).
- Bu dosyada `bddk-mcp info`: durum hazır, journal modu `delete`, derleme parmak
  izi güncel, sync hatası yok.
- Bu dosyadan `bddk-mcp export`: `seed_data/` ile bayt bayt aynı (`documents.json`,
  `decision_cache.json`, manifest ve 319 `.npy` dosyası).
- Düzeltmelerden önce yazılan kabul denetimleri (hepsi `main` üzerinde başarısız
  olmuştu): corpus araçları için anlamsal arama 22/22, bölüm sorgusu 34/35 (35.
  sorgu artık daha iyi cevap veriyor: metin penceresi yerine paragraf), ayrıştırıcı
  23/24, katalog 21/23, çeşitli 2/3, bilgi teknolojisi ailesi 6/11; canlı BDDK
  araçları 13/13. Kalan her başarısızlık bilerek ertelenen bir maddedir
  (aşağıda).
- GitHub Actions, `8d124b9` dahil her gönderilen baş için başarılı; `image-smoke`
  işi dahil bütün işler iki kez başarıyla bitti.

Doğrulanamayanlar:

- mevzuat.gov.tr geliştirme ortamından cevap vermedi: mevzuat sayfaları için sync
  değişiklikleri (karakter kümesi, tablo satırları, katalog alanı yenileme) yalnızca
  sabit dosyalar ve sahte taşıyıcılarla test edildi; 47 yeni `https` kaynak adresi
  açılamadı.
- LightOCR (GPU) yolu çalıştırılmadı. Docker imajı yerelde kurulmadı (Docker
  servisi yok); imajı yalnızca CI'daki `image-smoke` işi kurdu ve denedi.

Ertelenenler (sahibin kararı için):

- "kredi kartları" sorgusunda 758 sayılı karar, 5464 sayılı Kanun'dan önce
  geliyor (ikisi her anahtarda eşit; tarih belirliyor).
- Harf düzeltme: `ayni sermaye` (düzeltme işareti olmadan yazılmış) hâlâ `aynı
  sermaye` diye aranıyor; corpus sayıları sözcüğü belirsiz göstermiyor.
- On beş yönetmelik eklerinden yoksun saklanıyor (araçlar bunu artık söylüyor);
  ekleri getirmek mevzuat.gov.tr'ye ulaşan bir makinede yapılacak bir sync işidir.
- Rehber ve Genelge kayıtlarının katalogda kabul eden karar ya da genelge numarası
  yoktur; bu yüzden "2023/1 sayılı genelge" katalog aramasında hiçbir şey bulmaz.
  Numarayı metinden doldurmak karar alanlarının anlamını kaydıracağı için yapılmadı.
- 909 ve 917 aynı genelgedir (iki başlıkla).
- `mevzuat_20029` EK-1 Tablo 1'de kaynakta `≤` olan yerde `£` görünüyor (Symbol
  yazı tipi); kaynak denetlenemediği için onarılmadı.
- 9268 sayılı karar (802): ikinci ve üçüncü tebliğin aynı maddelerinin kendi
  satırları yok (özdeş içerik tekilleştirmesine dokunulmadı). 915 numaralı belgedeki
  `N)` ana hat ayrıştırılmıyor. 949'daki kaynak baskı hataları iki "60"ı da
  adreslenemez bırakıyor.
- Sunucu imajı için yalnızca CPU'lu torch (PyTorch indeksi geliştirme ortamından
  erişilemedi), Compose sağlık denetimi ve CI'da önbellekli imaj kurulumu.
- Eski taslak PR'lar #157, #181, #182 ve #185 artık birleştirilemez (#181'in kodu
  `main`'de). Dependabot #198 (soupsieve 4.0) ayrı bir çalışma ağacında tam paketi
  geçti; #199 (Python 3.15 temel imajı) birleştirilmemelidir.
- `.claude/settings.json` kancaları hâlâ bozuk ve dokunulmadı; sürüm hâlâ 5.0.1 ve
  etiketsiz.

### Değişti — ikinci bakım turu: bağımsız denetim ve tasarım incelemesi (2026-11-12)

Aynı gün ikinci tur: bağımsız denetimin ve dört bakış açılı tasarım
incelemesinin bulguları uygulandı, ardından çapraz inceleme yapıldı.
Değişiklikler önce ağ erişimi olmayan bir ortamda sahte yanıtlarla test edildi;
sonra gerçek tokenizer ve embedding modeliyle tam bir corpus kuruldu ve tool'lar
BDDK canlı kaynağına karşı denendi. Neyin doğrulandığı ve neyin doğrulanamadığı
en sondaki "Doğrulama" başlığındadır.

**Yükseltme notu.** Bu turdan önce üretilmiş bir corpus dosyası, 636 ve 774
numaralı belgelerin eski karar tarihlerini (07.02.2013 ve 14.02.2020; seed'de
artık karar metninde yazan 31.01.2013 ve 13.02.2020 var) ve eski madde
başlıklarını korur. Başlık değişikliği 79 belgede 1.596 başlıktır: `MADDE`
satırında başlık yoksa başlık artık üstündeki başlık satırından gelir,
önceden ilk fıkra metni olurdu. Hiçbir içerik özeti değişmediği için düz bir
`bddk-mcp build` "dosya seed ile zaten uyumlu" der ve eski değerleri bırakır.
Sahibin onayıyla yeni bir dosya üretin (`bddk-mcp build --corpus <yeni yol>`;
yeni dosyada her belge yeniden bölündüğü için tokenizer ağdan ya da
`BDDK_EMBEDDING_MODEL_PATH` üzerinden yüklenebilmelidir), `bddk-mcp info --corpus
<yeni yol>` ile kontrol edin, sonra hiçbir sunucu açık tutmazken eski dosyanın
yerine koyun; gerekirse ardından `bddk-mcp export`. Chunk metinleri değişmediği için yeniden embedding gerekmez.
Docker imajı her seferinde yeni dosya üretir, bundan etkilenmez.

> Bu not üçüncü bakım turu (2026-11-14) tarafından değiştirildi: artık düz
> `bddk-mcp build` yeterlidir; elle yeni dosya üretip değiştirmek gerekmez.

HTTP:

- `/mcp` üzerinde `POST` dışındaki her yöntem (`PUT`, `PATCH`, `OPTIONS`,
  `HEAD`, `TRACE` dahil) artık admission'dan önce, gövde okunmadan 405 ve
  `Allow: POST` ile reddedilir. Önceden yalnızca `GET` ve `DELETE` böyleydi;
  diğerleri concurrency slot'u tutarak SDK'ya geçiyordu.
- `alg` üyesi olmayan bir JWK artık anahtar türüne göre denetlenir (RS*/PS* için
  RSA, ES* için eşleşen eğrili EC). `BDDK_JWT_ALGORITHMS` izin veriyorsa bu
  anahtarla PS256, RS384 ve RS512 de kabul edilir. Anahtar türü uymayan token
  reddedilir.
- `BDDK_HTTP_MAX_BODY_BYTES` 4 MiB üstünde de (en çok 16 MiB) geçerli olur.
  Önceden SDK'nın kendi 4 MiB sınırı ayardan bağımsız 413 veriyordu.
- İstek gövdesi geri verildikten sonra uygulamanın `receive()` çağrıları gerçek
  bağlantıyı bekler; istemcinin bağlantıyı kapatması artık görülür.

Tool çıktıları, istemciye görünen sözleşme (yalnızca ekleme; hiçbir alan
yeniden adlandırılmadı ya da silinmedi):

- Yeni isteğe bağlı argümanlar: `get_document_section` için `start_char` (aynı
  numaralı birkaç bölümden birini başlangıç konumuyla seçen, `0` veya daha büyük
  tamsayı; yalnızca o corpus dosyası için geçerlidir, atıf değildir).
  `search_bddk_regulations` için `keywords` artık isteğe bağlı (varsayılan
  boş): kategori veya `date_from`/`date_to` ile birlikte boş bırakılırsa süzülmüş
  kataloğu en yeniden başlayarak sayfalar; ne süzgeç ne anahtar kelime yoksa
  `INVALID_INPUT` döner.
- Yeni isteğe bağlı çıktı alanları: `SectionSearchResponse` için
  `inferred_document_filter_applied`, `inferred_document_filter_dropped` ve
  `parsed_section_ref`; `RegulationCatalogResponse` için `undated_excluded`; `DocumentSearchItem` için `match_type`, `section_type`,
  `section_ref`, `source_url` ve `decision_number`; `SectionItem` için
  `stem_match`, `parent_section_type`, `parent_section_ref`,
  `stored_span_capped`, `original_end_char`, `continuation_of_section_type`,
  `continuation_of_section_ref`, `continuation_of_section_end_char` ve
  `document_structureless`; `EvidenceReference` için `source_downloaded_on`;
  `DocumentHistoryResponse` için `current_body` ve `resolved_document_id`.
- `match_strength` yeni bir değer aldı: `keyword`. Sorgudaki hukuki atıfla (madde
  numarası, karar numarası, tarih) birebir eşleşen FTS sonuçları artık
  `[keyword match on the legal reference in the query; no semantic score]`
  etiketiyle gelir; `relevance` 0.0 düşük skor değildir ve bu sonuçlar zayıf
  eşleşme sayılmaz. Sunucu talimatının 7. kuralı bu sonuçları %50 kuralından
  muaf tutar, onları doğrulanacak ipucu olarak tanımlar.
- Yeni hata kodu `INSUFFICIENT_DATA`: `analyze_bulletin_trends` ikiden az gözlem
  olduğunda yeniden denenemeyen bu hatayı döner. `compare_bulletin_metrics`
  tablosu aynı durumda `HATA` yerine nedenle birlikte `YETERSİZ VERİ` yazar.
- `get_document_history` kayıtlı olmayan bir belge numarası için boş sonuç
  yerine `NOT_FOUND` döner. `get_bddk_document` ve `get_document_history`
  `document_id` için diğer tool'larla aynı katı kalıbı kullanır (harf, rakam, `_`
  ve `-`, en çok 64 karakter); `.` veya `:` içeren numara `INVALID_INPUT` olur.
  `page_number` ve `max_pages` katı tamsayıdır: `true` ve `"2"` reddedilir.
  Çıplak numaralar `mevzuat_` veya `bddk_` önekiyle çözülür.
- `get_document_history` her cevabın başına, veri çerçevesinin dışında sabit bir
  uyarı koyar: bu corpus dosyasının yerel metin değişikliği kaydıdır, tadil
  tarihçesi değildir. Mevcut gövde "Current stored body (not a version)" satırıyla
  ayrı bildirilir. Sürüm ve katalog zamanları artık UTC yazılır (` UTC` son eki);
  önceden sunucunun yerel saatiydi ve son ek yoktu.
- Belge durumu: BDDK katalog sınıfı Mülga Düzenleme veya Düzenleme Taslağı olan
  belgelerde `Document status: ... MÜLGA (repealed)` ya da `TASLAK (draft)` satırı
  ve aynı metinde bir uyarı çıkar (`get_document_section`,
  `search_document_sections`, `get_bddk_document`, `search_document_store`,
  `search_bddk_regulations`). Sunucu talimatına 22. kural eklendi: bu işaretli
  belge güncel hukuk gibi sunulmaz; işaretin olmaması yürürlükte olduğunu
  göstermez. `get_bddk_document`, `search_document_store` ve
  `search_bddk_regulations` section tool'larındaki hukuki uygulanabilirlik
  uyarısını da taşır.
- Kaynak tarihleri: section çıktıları `Decision date / number: T / N` ve `Text
  obtained from the source on: YYYY-MM-DD (UTC download date; not a statement
  that the text is current)` satırlarını yazar; indirme tarihi kayıtlı değilse
  `unknown`. `get_bddk_document` başlığı kaynak tarihi satırını alır, kanıtı
  `content_hash` ve `source_downloaded_on` taşır. `search_bddk_regulations` artık
  `Versions: N (latest: X)` yerine "Replaced bodies in this corpus file: N ...; a
  local text-change log, not amendment history" yazar ve her sonuca "Catalog
  source (not a validated citation)" satırı ekler.
- `get_bddk_document` başlığı artık "sarmalama yok" demez: sayfalar
  `PAGE_SIZE` karakterlik sabit pencerelerdir ve bir kelimeyi, tablo satırını
  veya formülü kesebilir; çok sayfalı çıktıda `---` ve `### Page N/T` satırları
  tool ayırıcısıdır. Çift sayıda olmayan `$$` işaretiyle ya da tablo satırı
  ortasında biten, son olmayan sayfa metinde ve `warnings[]` içinde uyarı alır.
  Depolama hatası artık "belge yok" sayılmaz; temizlenmiş `TOOL_EXECUTION_FAILED`
  olarak çıkar.
- Alıntı kontrolü ve kısaltılmış hükümler: kayıtlı pencerede bulunmayan alıntı
  artık `not_found` değil `unavailable` döner (neden `reference_truncated`,
  boşluk `quotation_reference_truncated`); pencerenin tamamına eşit alıntının
  kapsamı `excerpt` olur. Kısaltılmış bir hüküm gerçek uzunluğunu yazar
  ("Stored window capped at 20,000 of N characters ..."). Hükmün devamını
  taşıyan `govde` satırları "continuation of <tür> <no>" etiketini alır, hükmün
  gerçek bitişini aşan satırlar bunu söyler; bunlar için "yasal hüküm olarak
  atıf yapmayın" uyarısı yerine o hükme atıf yapıp `get_bddk_document` ile
  doğrulama uyarısı gelir. Bu eski uyarı yalnızca yapılı belgelerin gerçek artık
  satırlarında kalır.
- Madde yapısı olmayan belgeler: `search_document_sections` artık bu
  belgelerin (çoğu Kurul Kararı; 319 belgenin 204'ü) `govde`
  satırlarını varsayılan olarak da döndürür ve "full-text window (this document has no
  article structure)" diye etiketler; belgeye başlık ve karar tarihiyle atıf
  yapılması istenir. `search_document_store` aynı etiketi ve aynı karar satırını
  kullanır; bu satır artık `Decision date / number: T / N` biçimindedir. Bu
  satırlarda `SectionItem.heading` boştur (önceden genel `govde` başlığıydı).
  Yapılı belgelerin `govde` satırları `section_type=govde` verilmedikçe yine
  gelmez.
  > Üçüncü bakım turu (2026-11-14) tarafından değiştirildi: varsayılan arama her `govde` satırını arar.
- fıkra ve bent satırları tekil adres değildir: çıktı artık "Parent: madde N"
  (ya da `gecici_madde`/`ek_madde`) satırı yazar ve ipucu "bu satırlar üst madde
  taşımaz" demez; tam hüküm için üst madde istenir.
- `search_bddk_regulations`: bağlaç sözcükleri (sayılı, hakkında, ilişkin, dair,
  göre, ile, ve, veya, no, nolu, numaralı, tarihli, hk) yok sayılır; belge türü
  sözcükleri (yönetmelik, tebliğ, genelge, rehber, karar, kanun, taslak; her
  çekimiyle, ASCII ya da Türkçe harfle) hiçbir zaman zorunlu değildir, yalnızca
  başlığında ya da kategorisinde o türü taşıyan belgeleri öne alır. İçerik
  sözcükleri başlıkta en az 5 karakterlik ortak kökle de eşleşir; tam başlık
  eşleşmesi kök eşleşmesinin, karar numarası eşleşmesi ikisinin önündedir.
  > Üçüncü bakım turu (2026-11-14) tarafından değiştirildi: katalog araması artık alt dizeyle ve kök ön ekiyle
  değil, tam kelimeyle ya da aynı kökün çekimiyle eşleşir.
  "kanuni takip" kanun belgelerini, "rehberlik" rehberleri getirmez. Özet başlığı
  tekrar ediyorsa (319 kayıttan 318'i) özet satırı yazılmaz. Sonuç yoksa metin
  "bu corpus kataloğunda (N belge)" eşleşme olmadığını ve yokluğun enstrümanın
  var olmadığını göstermediğini söyler; tool açıklaması BDDK sitesinde değil yerel
  katalogda aradığını belirtir.
- `search_bddk_regulations` tarih süzgeci: karar tarihi okunamayan katalog
  kayıtları süzgece alınamaz; metin, uyarılar ve `undated_excluded` kaç kaydın
  atlandığını söyler ("K catalog entries have no decision date and were not
  considered by the date filter"). Sonuç boşsa metin artık "corpus'ta
  olmayabilir" demek yerine tarih sınırsız yeniden denemeyi önerir. Tarih
  argümanlarının açıklaması bu uyarıyı taşır.
- `search_bddk_announcements` kategorilerin tümünde en yeniden başlayarak
  listeler, tarihsizler sonda; her satır `[kategori]` yazar. 20'den fazlaysa "showing
  the 20 most recent of N" der ve "... and K more" ile biter.
- `search_document_store` ile `search_bddk_regulations` önbelleği corpus yazımından
  sonra eski cevap vermez (önbellek anahtarı corpus değişim belirtecini içerir).
  Yalnızca gevşetilmiş OR geri dönüşüyle bulunan sonuçlar `fts_exact` olmaz,
  normal anlamsal eşik ve boşluk süzgecine tabidir.
  > Üçüncü bakım turu (2026-11-14) tarafından değiştirildi: skor boşluğu kesimi kaldırıldı.
- `DocumentSearchItem.relevance` açıklaması artık sıralamayı yanlış anlatmaz
  (önce hybrid sonuçlar skora göre, sonra `fts_exact` BM25 sırasıyla, sonra
  kalan vector/FTS sonuçları skora göre). Çıktı şema açıklamaları sayfa ve
  bölüm içeriğini "exact stored characters (no sanitization)" diye tanımlar;
  `DocumentResponse.quality` tüm kayıtlı gövdeyi kapsar.

Bölüm araması:

- Sorgudaki bir sayı kayıtlı bir belge numarasına eşitse (`kredi 90 gün` →
  belge 90) artık yalnızca tam, tam kelime ve çekim toleranslı geçişlerde o
  belgeye kapsam çizer. Orada eşleşme yoksa kapsam bırakılır ve önce katı geçiş,
  sonra gevşek geri dönüş tüm belgelerde çalışır. Önceden gevşek geri dönüş de
  o tek belgede kalıyor ve ilgisiz sonuç ya da boş cevap veriyordu. Kapsam
  uygulandığında metin "the search was limited to document N because of the number
  N in the query ..." der ve `inferred_document_filter_applied` true olur;
  bırakıldığında not sayıyı ve nedeni yazar. Tanımlı olmayan bir numara hiç kapsam
  sayılmaz. Açıkça verilen `document_id` hâlâ kesin süzgeçtir.
- TFRS, TMS, UFRS, UMS, IFRS, IAS, BDS, TFRYK, UFRYK, IFRIC, BOBİ FRS ve Basel
  sözcüklerinden sonra gelen sayı, COVID-19 ve "yıl..." ile biten 19xx/20xx yılı
  artık sorgudan belge numarası diye okunmaz.
- Belge belirlenmeden verilen bir bölüm göndermesi ("madde 9") artık sessizce
  düşmez: metin ve `warnings` bunun süzgeç olarak uygulanmadığını ve
  `search_bddk_regulations` ardından `get_document_section` çağrılacağını söyler;
  `section_ref` boş kalır, ayrıştırılan değer `parsed_section_ref` içindedir.
  "9. madde", "9 uncu madde", "10'uncu maddesinde" ve "ek/geçici" önekli biçimler
  madde olarak ayrıştırılır, sayı belge numarası sayılmaz ("5411 sayılı Kanunun 10
  uncu maddesi" → belge 5411, madde 10).
- Kesin eşleşme azsa aynı kapsamda çekim toleranslı (ön ek kök) eşleşmeler
  tamamlanır; `stem_match` true, sıra boş ve "inflection-tolerant match" satırı
  vardır. Gevşek geri dönüş yalnızca iki geçiş de boşsa çalışır. Tam kelime
  sonucu olmadığında etiket "exact-word hits'ten sonra listelendi" demez.
  Zaten tam referansla bulunmuş bir sonuç `stem_match` sayılmaz.
  > Üçüncü bakım turu (2026-11-14) tarafından değiştirildi: gevşek sonuçlar artık kök eşleşmelerinin arkasına
  eklenir.
- NO RESULTS metni belge veya bölüm türü süzgecini kaldırmayı yalnızca çağıran o
  argümanı verdiyse önerir.
- Madde başlığı artık `MADDE` satırında başlık yoksa üstündeki başlık satırından
  alınır ("Tanımlar"; önceden "(1) Bu Yönetmelikte yer alan;"), başlık satırındaki
  değişiklik notu da başlığa girer (`mevzuat_38416` madde 14). Böylece
  `get_document_section(heading="Tanımlar")` ve başlık ağırlıklı arama bulur.
  Bölüm türü, numara, konum, içerik, hash ve sıra 319 belgenin hiçbirinde
  değişmedi; chunk sınırları ve seed vektörleri geçerli kalır. Etki için yukarıdaki
  yükseltme notuna bakın.
- Kısaltma notunun sözcükleri (`karakterden kısaltıldı`, `get_bddk_document` ...)
  bu tur sonrası üretilen corpus dosyalarında bölüm FTS dizininde yer almaz;
  eski dosyalarda dizin yeniden üretilene kadar kalır.

Corpus, seed ve CLI:

- Yeni komut `bddk-mcp info [--corpus YOL]`: corpus dosyasını salt okunur açıp
  paket sürümünü, corpus özetini (saklanan belge metinleri üzerinden 12
  karakterlik özet), belge, chunk ve katalog sayılarını, embedding modelini,
  şema sürümünü, dosya boyutunu ve journal modunu yazar; hazır değilse sorunları
  sıralar ve 1 ile çıkar. `serve` başlangıç denetimi geçince aynı kimliği tek
  `Corpus ready: ...` satırıyla loglar. `CorpusReadiness` iki isteğe bağlı alan
  aldı (`schema_version`, `digest`); `/health` cevapları değişmedi.
- `bddk-mcp export` hazır olmayan bir corpus dosyasını reddeder (tek satır hata,
  çıkış kodu 1) ve seed dizinine hiçbir şey yazmaz.
- Yazıcı (build, sync, betikler) kapanırken dosyayı rollback-journal (`delete`)
  kipinde bırakır; salt okunur açılış artık yanında `-wal`/`-shm` üretmez. Bu en
  iyi çaba esasıdır: bu turdan önce üretilmiş ya da geçişi başarısız olmuş dosya WAL
  kipinde kalır (`info` bunu gösterir); `bddk-mcp build` çalıştırmak yazıcı açıp
  kapattığı için dosyayı dönüştürür.
- Okuma izni, salt okunur dizin ya da "açılamıyor" hatası artık "geçerli bir
  corpus değil, build çalıştırın" yerine izin sorunu olarak bildirilir. Hazır
  değil ipucu yalnızca `bddk-mcp build` der; `sync` eşdeğer çare olarak
  önerilmez.
- Yazıcı, başka şema sürümündeki dosyayı, `meta` tablosu olmayan bir SQLite
  veritabanını ve SQLite olmayan dosyayı değiştirmeden reddeder.
- Boş gövdeli seed belgesi `sha256('')` özetiyle saklanır; build tekrarında
  atlar ve export edilmiş seed yeniden build olur. Boş gövdeyi dolduran güncelleme
  sürüm arşivi oluşturmaz.
- `bddk-mcp build` chunk'lanacak bir şey varsa tokenizer'ı ilk yazımdan önce
  yükler; çevrimdışı bir makinede erken ve temiz hata verir, yeni oluşturduğu
  dosyayı siler. "Seed verisi yok" hatası okunan dizini söyler.
- 636 ve 774 numaralı Kurul Kararı kayıtlarının karar tarihi, karar metninde
  yazan Karar Tarihi'ne düzeltildi (31.01.2013, 13.02.2020).

Sync:

- Düz `bddk-mcp sync` (`--force` olmadan), metni kayıtlı ama güncel chunk'ı
  olmayan belgeyi indirmeden, kayıtlı metinden yeniden indeksler; metin ve
  `extraction_method` değişmez. Sonuç yöntemi `reindexed`, başarısızlık
  `reindex_failed` olarak kaydedilir. Özet satırı artık `Sync: T total, D
  downloaded, R reindexed, S skipped, F failed, Xs`; `SyncReport` isteğe bağlı
  `reindexed` alanı aldı.
- Mevzuat `*-ek.zip` içindeki ek metni artık saklanan markdown'a girer ve ek
  `<pre>` satırları ayrı satır kalır.
- İç içe HTML tablosu dış hücresinin içinde bir kez, `;` ile birleştirilmiş düz
  metin olarak çıkar; hayalet satır oluşmaz. `colspan`/`rowspan` 1–100 aralığına
  sıkıştırılır, 0, negatif ya da sayı olmayan değer 1 sayılır. Eksik `</tr>` ya da
  `</td>` yüzünden iç içe düşen satır ve hücreler artık atılmaz.
- Çıktı ızgarası 200.000 hücreyi aşacak bir tablo ızgara yerine düz hücre
  metni olarak yazılır ve uyarı loglanır (çok geniş `colspan` ile şişirilmiş
  tablolar bellek ve süre tüketiyordu). Bekleyen `rowspan` hücreleri de bu
  sayıya girer. Bir belgenin bütün tablolarının ızgaraları birlikte 2.000.000
  hücreyi geçecekse kalan tablolar da düz metin olarak yazılır.
- Mevzuat hata sayfası dönen bir iframe ya da div artık indirmeyi bitirmez;
  GeneratePdf, statik PDF, `.htm` ve diğer adaylar denenir.
- Çıkarma sırasında oluşan bir istisna sync'ten kaçmaz: gerçek belge numarasıyla
  `sync_failures` içine yazılır ve CLI `[<belge no>] Extraction failed: ...`
  yazar (önceden `[unknown]`). Eski OLE `.doc` indirmesi "legacy .doc is not
  supported (OLE Word file)" nedeniyle başarısız olur. HTML ayrıştırma hatası
  markitdown'a düşer, markitdown istisnası başarısız çıkarma sayılır.
- HTML çözümleme sırası: katı UTF-8; olmazsa, en az bir geçerli çok baytlı
  karakter çözülebiliyorsa başıboş baytlar windows-1254 okunan UTF-8; olmazsa
  bildirilen karakter kümesi (HTTP ya da `<meta>`); en son windows-1254.
  Bildirilen tek baytlık küme geçerli UTF-8 baytların önüne geçmez. Metin
  kodlaması olmayan bildirimler (`zlib`, `hex`, `base64`, `rot13`, `bz2`, `uu`)
  yok sayılır ve çıkarma bunlar yüzünden başarısız olmaz.
  > Üçüncü bakım turu (2026-11-14) tarafından değiştirildi: geçerli çok baytlı karakterler onarılan baytlardan
  çok olmalıdır; Batı etiketi taşıyan Türkçe sayfa windows-1254 okunur.
- LightOCR: `max_new_tokens`'a EOS olmadan ulaşan sayfa backend'i başarısız
  sayar ("page N of M" loglanır); zincir uyarılı `_degraded` backend'lere düşer.
  Boş sayfalar loglanır ve sayılır. Başarısızlık sınıfları artık `mevzuat_14036`
  gibi belge numaralarındaki 403/404'ü HTTP durumu diye okumaz.

Bülten ve analitik:

- `get_bddk_monthly` hücreleri BDDK'nın gönderdiği gibi geçirir: JSON sayısı
  en-US biçimiyle (`1,500`, `1,234.50`), metin hücreleri olduğu gibi yazılır;
  tablo bunu söyler ve eksik hücre `-` olur. Beklenmeyen cevap biçimi artık "veri
  yok" değil, yeniden denenebilir üst akış hatasıdır.
  > Üçüncü bakım turu (2026-11-14) tarafından değiştirildi: anlaşılamayan cevap biçimi yeniden denenemeyen
  bir hatadır.
- Önceki değer 0 olunca trend ve karşılaştırma tool'ları `0%` yerine yüzdenin
  hesaplanamadığını ("önceki değer 0") yazar; negatif tabanlarda `abs(önceki)`
  kullanılır. Trend etiketi son 4 noktanın net hareketine bakar (4'ten az
  noktada son adım); anlatı kaç nokta kullanıldığını söyler.
- Kurum rehberinde Türkçe büyük/küçük harfli iptal başlıkları (`Iptal`, `IPTAL`,
  noktalı büyük İ) tanınır, `active_only` bunları dışarıda bırakır.
- Özet penceresi ve aylık geriye yürüme, sunucunun saat diliminden bağımsız
  İstanbul (UTC+3) tarihini kullanır. Haftalık seri tarihler okunabiliyorsa
  eskiden yeniye sıralanır; boş haftalık dönem yeniden denenebilir üst akış hatası
  yerine "No data returned" yazar.

Kalite ve betikler:

- Kalite politikası `markdown-quality-assessment-v8`: herhangi bir `cid:` işareti
  ya da çift kodlanmış Türkçe metin (mojibake) belgeyi en az `warning` yapar.
  Seed'de hiçbir belgenin etiketi değişmedi. Mojibake desenleri Latin-1 ve
  ISO-8859-9 biçimlerini de kapsar.
  > Üçüncü bakım turu (2026-11-14) tarafından değiştirildi: politika v9'dur (yanlış kod sayfası işareti).
- Depolama temizleyicisi yalnızca gözden geçirilmiş dört antet sözcüğünü onarır
  (`BBANKACILIK`, `DDÜZENLEME`, `DDENETLEME`, `KKURUMU`); `AAOIFI`, `LLOYD` ya da
  `XXXXX` gibi gerçek kısaltmalar ve yer tutucular korunur.
- `scripts/scan_document_quality.py`: `--fail-on` raporda görünen sinyal adlarını
  kabul eder, etiketi temiz belgelerde de çalışır; bilinmeyen ad 2 ile çıkar.
  Rapor, chunk bütünlüğü sayıları sıfır değilken artık "tüm sinyaller temiz"
  demez; yeni `mojibake` anomali denetimi ve `QualityReport.signal_docs` alanı
  eklendi, rapor "Assessment flags" bloğunu yazar.
- `scripts/patch_doc.py`: corpus'un depolarken yeniden yazacağı metni reddeder
  (işaretleri adlandırır, `--dry-run`'da da); seed'i kanonik biçimde yazar. Yeni
  `--seed-dir`; varsayılan olmayan `--corpus` ile `--seed-dir` verilmezse seed
  yazılmaz ve bunu söyler.
- `scripts/inventory_dropped_formulas.py` açıklaması düzeltildi, raporları
  varsayılan olarak `quality_reports/` altına yazar. `scripts/mcp_fetch_full.py`
  `argparse` kullanır (`--help`, `--url`, belge numarası, sayfa numaraları).

Testler, ayarlar ve depo:

- Hygiene denetimi `.env.example` dışında izlenen her `.env.*` dosyasında ve
  Dependabot `uv`, `github-actions`, `docker` ekosistemlerinden birini
  kapsamıyorsa başarısız olur. Dependabot artık Dockerfile temel imajları için de
  haftalık güncelleme PR'ı açar.
- Tokenizer testi yüklenemediğinde nedeni ve çareyi söyleyen bir mesajla
  başarısız olur (hâlâ başarısızlıktır). Test paketi bu ortamda atlanan test
  içermeden çalıştı; `gpu` işaretli testler varsayılan olarak seçilmez.
- `.env.example` kodun okuduğu her değişkeni varsayılanıyla listeler ve hangilerinin
  yalnızca sync ya da OCR için olduğunu söyler. Üstteki not `docker compose`'un
  yalnızca `BDDK_HTTP_ALLOWED_HOSTS` ve `BDDK_HTTP_ALLOWED_ORIGINS` değişkenlerini
  aktardığını belirtir. `docs/DEPLOYMENT.md` sync'te yeniden indekslemeyi,
  `BDDK_PREFER_HTML_FOR_MEVZUAT` ayarını, izin mesajını ve yükseltme notunu anlatır.

Kaldırılanlar:

- `BDDK_EMBEDDING_DIM`, `BDDK_EMBEDDING_CHUNK_TARGET_TOKENS` ve
  `BDDK_EMBEDDING_CHUNK_TOKEN_OVERLAP` artık okunmaz; ayarlanırlarsa hata vermeden
  yok sayılır. Boyut (768), chunk boyutu (400 token) ve örtüşme (40) kod sabitidir.
- `BDDK_CHANDRA_MODEL` ve Chandra OCR backend'i (hiçbir sync yolu onu
  kurmuyordu), ilgili bağımlılık ve testler.
- `scripts/sanitize_seed_data.py` ve `scripts/mcp_smoke.py`.
  `scan_document_quality.py` için `--quality-failures` ve `--manifest`
  seçenekleri (`--manifest` zaten yok sayılıyordu).

Arama skoru:

- `search_document_store` artık gösterdiği `relevance` değerini embedding
  modeline göre kalibre eder: sıralama skoru (ham cosine ile kelime ve ifade
  katkıları; sıralama ve skor aralığı filtresi değişmedi)
  `intfloat/multilingual-e5-base` için 0.82–0.96 aralığından 0–1'e taşınır;
  hiçbir anahtar kelime eşleşmezse yalnızca gösterilen değer düşürülür.
  `semantic_relevance` ham cosine'dir; eleme eşiği ham cosine'e uygulanır ve
  varsayılanı bu model için 0.80, başka modeller için 0.50'dir
  (`BDDK_SEMANTIC_THRESHOLD` hâlâ geçersiz kılar). Gerçek modelle 101 soruda
  ölçüldü: 40 alan içi sorunun 40'ı yine "strong"; 40 alan dışı sorunun 34'ü
  önceden "strong" iken artık 38'i "weak" ya da sonuçsuz. Ölçüm betiği
  `scripts/calibrate_relevance.py`; ayrıntı ve sınırlar
  [Document Quality](docs/DOCUMENT_QUALITY.md#displayed-search-relevance).

Doğrulama (2026-11-12):

Gerçek tokenizer ve embedding modeliyle (`intfloat/multilingual-e5-base`,
sabitlenmiş revizyon):

- Seed'den tam `bddk-mcp build`: 319 belge, 8.556 bölüm, 13.721 chunk. Chunk'ların
  hepsi seed önbelleğinden geldi, hiçbiri yeniden gömülmedi; yani bu turdaki
  ayrıştırıcı değişiklikleri hiçbir chunk metnini değiştirmedi.
- Bu dosyadan alınan `bddk-mcp export`, `seed_data/` içeriğini bayt bayt geri
  verdi (iki JSON dosyası, manifest ve 319 vektör dosyası).
- Test paketi atlanan ya da başarısız test olmadan geçti; gerçek tokenizer testi
  (`test_real_token_chunker_produces_exact_document_slices_for_every_document`)
  dahil.
- Tool'lar gerçek sunucu nesnesi üzerinden, tam corpus ve gerçek modelle
  çağrıldı: anlamsal arama, bölüm araması, başlıkla madde bulma
  (`heading="Tanımlar"`).

BDDK canlı kaynağına karşı:

- Haftalık bülten, aylık tablo, trend, karşılaştırma, özet, duyuru ve kurum
  rehberi tool'ları gerçek cevaplarla çalıştı. Aylık tablo dönem verilmeden
  Eylül 2026'ya gitti; iptal edilmiş banka kurum rehberinde işaretli geldi;
  duyurular en yeniden başlayıp "514'ün en yeni 20'si" dedi.
- Bir Kurul Kararı (belge 779) geçici bir corpus kopyasına `--force` ile yeniden
  senkronize edildi: belge indirildi, CPU zinciriyle çıkarıldı
  (`pdftotext_degraded`), yeniden indekslendi, eski gövde sürüm olarak
  arşivlendi ve dosya hazır kaldı.
- Deneme ortamında DNS çözümleyici yoktu; bu yüzden yalnızca deneme betiğinde
  DNS ön kontrolü devre dışı bırakıldı. Tam host ve yönlendirme kontrolleri
  etkindi; depodaki kod değişmedi.

Doğrulanamayanlar:

- mevzuat.gov.tr deneme ortamından cevap vermedi (bağlantı zaman aşımı). Sync'in
  mevzuat'a özgü değişiklikleri (ek metni, hata sayfası geçişi, karakter kümesi,
  tablo sınırları) yalnızca sahte yanıtlarla test edildi. Gerçek mevzuat
  HTML'sinde eksik `</tr>`/`</td>` ne sıklıkta görülüyor, ölçülmedi.
- LightOCR (GPU) yolu çalıştırılmadı; kesilme denetimi sahte model ile test
  edildi.
- Docker imajı kurulmadı.

### Değişti — bakım turu: denetimden çıkan düzeltmeler (2026-11-12)

Kod tabanının tamamı gözden geçirildi; doğrulanan 80 bulgunun hiçbiri yüksek
veya kritik değildi. Bu turda düzeltilenler aşağıdadır.

HTTP:

- `/mcp` üzerinde `GET` ve `DELETE` artık Host/Origin kontrolünden sonra,
  admission'dan önce 405 ve `Allow: POST` ile reddedilir. Sunucu stateless
  JSON çalışır ve server-initiated stream sunmaz; buna rağmen SDK kimliği
  doğrulanmamış bir `GET /mcp` isteğini SSE stream olarak açık tutuyor ve bir
  concurrency slot'u harcıyordu. Birkaç açık stream health probe'lar dahil
  bütün istekleri kilitleyebiliyordu.
- uvicorn `limit_concurrency` kaldırıldı. Bu ayar yalnızca açık duran
  bağlantıları sayıp `Retry-After` içermeyen bir 503 döndürüyordu; tek
  concurrency sınırı artık middleware limiter'dır. IPv6 istemcilerin
  rate-limit anahtarı /64 ağıdır.
- JSON log formatı retry alanlarını (`attempt`, `max_retries`, `max_attempts`,
  `http_method`, `upstream_boundary`, `status_code`) yazar; hiçbir kodun
  üretmediği `doc_id`, `query`, `result_count` anahtarları çıkarıldı.
  `AuthSettings.validate_token_resource=False` açıkça ayarlandı (audience
  kontrolünü `JwtTokenVerifier` yapar; davranış değişmedi).

Tool çıktıları:

- `get_bddk_monthly`: dönem verilmezse son 3 tamamlanmış ay yeniden eskiye
  doğru denenir ve çıktı kullanılan dönemi yazar. BDDK bir ayı haftalar sonra
  yayımladığı için "son tamamlanmış ay" çoğu zaman henüz yoktur; eski varsayılan
  ise sabit 12/2025 idi. BDDK'nın "bu döneme ait veri yok" cevabı
  (`success=false` ve "veri bulunma…" mesajı) veri yok olarak döner ve
  BDDK'nın mesajı çıktıya yazılır; başka her `success=false` cevabı ve
  beklenmeyen cevap biçimi hata sayılır.
  `year` ve `month` birlikte verilir ya da hiç verilmez.
- `compare_bulletin_metrics` en çok 4 metrik kabul eder; beşinci metrik artık
  sessizce atılmaz, şema reddeder. `get_bddk_bulletin` en yeni 60 gözlemi yazar
  ve liste kesildiyse "Son 60 / N gözlem gösteriliyor." der.
- `analyze_bulletin_trends` düşüşleri de sayar (sabit seri artık "yatay"),
  anlatı kullanılan son 4 veri noktasını söyler, boş başlık yerine metrik
  kimliği yazılır.
- `get_regulatory_digest` gerçek toplamları ve kesilen listeler için
  "... ve N daha" satırını yazar, kararların yerel corpus kataloğundan
  geldiğini söyler. Pencere bugünü içeren takvim günleridir (day=1, week=7).
- `get_bddk_document`: var olan bir belgenin aralık dışındaki sayfası artık
  `NOT_FOUND` değil, sayfa sayısını veren `INVALID_INPUT` hatasıdır.
- `get_document_section` quotation kontrolü önce saklanan hash'i doğrular,
  sonra alıntıyı kısaltma notu çıkarılmış yasal metinle karşılaştırır; kısaltma
  notu artık alıntı olarak "eşleşmez". fikra/bent satırlarının tekil adres
  olmadığı ve üst maddenin getirilmesi gerektiği çıktıda yazar.
- Section aramasındaki tek kelimelik `+400` özel durumu silindi. `relevance`
  alanı "heuristic sıralama skoru" olarak tanımlandı (olasılık ya da cosine
  değil).

Retrieval:

- Exact legal-reference sorgularında sıra: önce hem FTS hem dense ile bulunan
  (hybrid) sonuçlar, sonra yalnız FTS ile bulunan exact eşleşmeler (BM25
  sırasıyla), en sonda yalnız vector sonuçları. Önceki sırada FTS-only
  eşleşmeler hybrid sonucu limit dışına itebiliyordu.
- Belge quality değerlendirmesi artık yalnızca dönen sonuçlar için, bir kez ve
  event loop dışında yapılır (önceden her aday için ana thread'de çalışıyordu).
- Silindi: reranker, karakter tabanlı chunker ve hiçbir şeyi değiştirmeyen
  ayarlar (`BDDK_RERANKER*`, `BDDK_HYBRID_SEARCH`, `BDDK_RRF_K`,
  `BDDK_FTS_THRESHOLD`, `BDDK_EMBEDDING_CHUNK_SIZE`,
  `BDDK_EMBEDDING_CHUNK_OVERLAP`, `BDDK_EMBEDDING_CHUNK_MODE`,
  `BDDK_SYNC_CONCURRENCY`, `BDDK_STALE_CACHE_FALLBACK`). Token chunker
  değişmedi.

Corpus, seed ve CLI:

- Section parser, paragraf numarasını yalın basan KGK standartlarını
  (`kgk_tms_12`: 6 govde penceresi yerine 140 paragraf) indeksler ve kısaltılan
  govde pencerelerini kelime ortasında değil paragraf, satır ya da kelime
  sınırında bitirir (#181'in taşınmış hâli). 14 belgenin chunk'ları değişti:
  13.604 yerine 13.721 chunk. `seed_data/embeddings/` bu 14 belge için
  yenilendi; build yine hiçbir chunk gömmeden tamamlanır.
- `bddk-mcp export` iki seed JSON dosyasını tek kanonik biçimde yazar (id'ye
  göre sıralı, 2 boşluk girinti, LF, sonda yeni satır) ve `downloaded_at` ile
  `extracted_at` değerlerini korur; `build` ardından `export` seed dosyalarını
  byte byte geri verir. Seed dosyaları bir kez bu biçimde yeniden yazıldı;
  içerik değişmedi.
- On Kurul Kararı kaydının karar tarihi, sayısı ve başlığı düzeltildi (1121,
  1157, 1166, 1207, 1208, 1214, 1216, 1270, 751, 773). Scraper, BDDK'nın
  "(25.10.2018 - 8062 ) başlık" biçimindeki satırlarını da ayrıştırır.
- CLI: `--concurrency` pozitif tamsayı ister; boş ya da eksik seed ile `build`
  ve belge hatası olan `sync` exit code 1 verir; çalışma hataları tek satır
  yazılır. Okunamayan bir corpus dosyası not-ready hatası verir; başka modelle
  kurulmuş dosyaya build "dosyayı silip yeniden build edin" der.

Sync:

- Metni kaydedilmiş ama indekslemesi başarısız kalmış belge sonraki `sync`'te
  yeniden denenir. Yalnızca `_degraded` backend'lerin (pdftotext, markitdown)
  bulunduğu makinelerde mevzuat belgeleri önce HTML olarak alınır. HTML
  extractor yorum, doctype, CDATA ve processing instruction düğümlerini metne
  katmaz. `pdftotext` Windows'ta da çalışır.

Temizlik:

- Kaldırılan tasarımlardan kalan dosyalar silindi: `.gitlab-ci.yml`,
  `scripts/validate_all_pages.py`, `docs/DOCUMENTS.md`,
  `seed_data/corpus_scope.yml`, `document_quality_score.py --seed-dir` modu,
  kullanılmayan store metotları ve test yardımcıları.
- Dockerfile'da model indirme katmanı `COPY seed_data/` satırının üstüne
  alındı; seed değişikliği artık model katmanını geçersiz kılmaz.
- Windows'ta başarısız olan iki test (hook izin biti, `bddk-mcp.exe` adı)
  düzeltildi; dokümanlar kodla hizalandı.

### Eklendi — `seed_data/embeddings/` vektör cache'i (2026-11-10)

- `bddk-mcp export` artık chunk vektörlerini de yazar: belge başına bir float16
  `.npy` dosyası ve modelin adını, boyutunu ve her belgenin chunk metinlerinin
  SHA-256 özetini tutan `manifest.json` (`seed_data/embeddings/`, 319 belge
  için 21 MB). `bddk-mcp build` bir belgenin vektörlerini yalnızca yeni
  üretilen chunk metinlerinin özeti ve yapılandırılmış model manifest ile
  birebir eşleşirse cache'ten alır; aksi hâlde belgeyi yeniden gömer.
  `--force` cache'i yok sayar. Değişmemiş seed ile build, modeli hiç
  yüklemeden dizüstü CPU'da 816 saniye yerine 35 saniye sürdü ve birebir aynı
  chunk ve vektörleri üretti; Docker imaj build'indeki corpus adımı da aynı
  oranda kısalır. CLI çıktısı kaç chunk'ın gömüldüğünü, kaçının cache'ten
  geldiğini yazar.
- `search_document_sections` açıklamasındaki PostgreSQL kalıntısı
  (`ts_rank_cd`) SQLite FTS5 BM25 ifadesiyle düzeltildi; `uv.lock`'ta
  `setuptools` 84.1.0'a yükseltildi (Dependabot güvenlik uyarısı: 84.1.0
  öncesinde Windows yol kaçışı açığı).

### Değiştirildi — PostgreSQL + pgvector yerine tek SQLite corpus dosyası (2026-11-10)

- Corpus artık tek bir SQLite dosyası (`BDDK_CORPUS_PATH`, varsayılan
  `corpus/bddk.sqlite`): documents, document_versions, document_sections,
  chunks (float16 embedding BLOB), decision_cache, sync_failures ve meta
  tabloları; section ve chunk metni için FTS5 indeksleri
  (`bddk_mcp/store/corpus_db.py`). Serve süreci dosyayı salt okunur açar
  (`mode=ro`); airlock artık dosya kipinden gelir.
- Arama: dense retrieval numpy ile tüm chunk vektörleri üzerinde tam kosinüs
  (yaklaşık değil, kesin sonuç; birkaç yüz bin chunk'a kadar milisaniyeler),
  keyword retrieval FTS5 BM25 (Türkçe küçük harf ve diacritic normalizasyonu
  Python'da), ikisi RRF ile birleşir; reranker isteğe bağlı kaldı (2026-11-12'de reranker silindi). Section
  search de FTS5 BM25. 319 belgelik seed üzerindeki BKZ/backtesting regresyon
  sorgularının hepsi aynı section'ı ilk sırada buldu.
- Komutlar: `bddk-mcp build` (seed_data → corpus dosyası; section, chunk ve
  embedding üretir; güncelse atlar, `--force` yeniden üretir), `bddk-mcp export`
  (corpus → seed_data JSON), `bddk-mcp sync` (`--corpus`), `bddk-mcp serve`.
  `bddk-mcp migrate`, `bddk-seed` ve kök `seed.py` kaldırıldı.
- Docker imajı corpus dosyasını build aşamasında üretir; Railway'de veritabanı
  servisi, `preDeployCommand` ve DSN değişkenleri yok. `docker-compose.yml`
  tek servise indi. Script'ler `--corpus PATH` alır.
- Kaldırılanlar (son hâlleri `archive/postgres-2026-11-10` etiketinde):
  `bddk_mcp/migrations/` (11 modül + runner, 5.498 satır), `db_lifecycle.py`,
  `db_transport.py`, `db_compatibility.py`, `corpus_coordination.py`,
  `store/bulk_write.py`, retrieval profile hash katmanı, `deploy/postgres-local/`,
  `asyncpg` bağımlılığı, `BDDK_DATABASE_URL` / `BDDK_INGESTION_DATABASE_URL` /
  `BDDK_SCHEMA_OWNER_DATABASE_URL` / `BDDK_PG_POOL_*` / `BDDK_ALLOW_INSECURE_DATABASE`
  / `BDDK_TEST_DATABASE_URL` değişkenleri, pytest `postgres` işareti ve CI'daki
  Postgres işi. Test paketi artık hiçbir servis olmadan, geçici bir corpus
  dosyasıyla çalışır.
- Yeni bağımlılık: `numpy` (zaten sentence-transformers ile geliyordu).
- Model imzası: corpus dosyası hangi embedding modeli ve boyutla üretildiğini
  `meta` tablosunda tutar; farklı model yapılandırılırsa readiness reddeder.

### Kaldırıldı — yayın töreni, kimlik katmanı, iş kuyruğu, admin konsolu, telemetri (2026-11-09)

- 319 belgelik korpus için gereksiz olan katmanlar kaldırıldı; hepsi Git
  geçmişinde duruyor (son hâlleri `9ed84a0` commit'inde,
  `archive/pre-simplify-2026-11-09` etiketi):
  - İmzalı korpus yayın töreni: manifest doğrulama, Ed25519 imza, aşamalı
    doğrulama/aktivasyon, nesil saklama, katalog bütünlük denetimi ve aktif
    yayın muhafızı (`corpus_manifest.py`, `corpus_publication.py`,
    `corpus_generations.py`, `corpus_serving.py`, `catalog_integrity.py`,
    `release_yaml.py`, `resources.py`, `scripts/sign_corpus_manifest.py`,
    `deploy/trust/`). `bootstrap`, `verify-corpus`,
    `verify-and-stage-corpus-release`, `activate-corpus-release`,
    `retain-corpus-generation`, `publish-corpus-release` ve `admit-next-upload`
    komutları gitti; kurulum artık `bddk-mcp migrate` + `bddk-seed import`.
    `bddk-seed import` imza ve manifest okumaz; parçaları ve gömmeleri belge
    metninden yeniden üretir; türetilmiş `seed_data/chunks.json` (19 MB) ve
    `corpus_scope.sig` silindi, `scripts/regen_chunks_seed.py`, tek seferlik
    `repair_943_page_furniture.py` / `repair_rg_box_interleave.py` scriptleri
    ve F1 değerlendirme testi (`tests/test_f1_score.py`) kaldırıldı.
    Uygulanmış v0005–v0011 migration'ları değişmedi; oluşturdukları yönetişim
    tabloları şemada kullanılmadan kalıyor.
  - Çoklu PostgreSQL kimliği sözleşmesi (`db_identity.py`, `deploy/postgres/`
    rol/grant SQL'i, CI'daki rol matrisi). Tek `BDDK_DATABASE_URL` yeter;
    `BDDK_SCHEMA_OWNER_DATABASE_URL` ve `BDDK_INGESTION_DATABASE_URL` ayrı
    login kullanan kurulumlar için isteğe bağlı kaldı ve ona düşer.
  - Operatör profili ve 14 operatör aracı ile Postgres destekli iş yöneticisi
    (`bddk_mcp/jobs/`, `tools/sync.py`, `tools/admin.py`, `ingest/backfill.py`).
    Belge indirme artık senkron `bddk-mcp sync` komutu: kataloğu
    `decision_cache` tablosundan okur, `--refresh-catalog` ile önce BDDK'dan
    yeniler; eski `.cache.json` yolu, `doc_sync.py`'nin kendi komut satırı ve
    hiçbir aracın okumadığı `cache_status` istatistikleri kaldırıldı.
  - Kaldırılan katmanların geride bıraktığı artık kod: istemcideki canlı belge
    çekme yolu (`get_document_markdown`), mağaza istatistikleri ile liste/içe
    aktarma yardımcıları, karakter tabanlı eski parçalayıcı, `check_updates`,
    korelasyon kimliği yardımcıları ve `initialize` uyumluluk sarmalayıcıları.
  - Admin konsolu (`bddk_mcp/admin/`, `bddk-mcp admin-ui`, Railway admin
    servisi) ve `jinja2` bağımlılığı.
  - Telemetri ve sayaçlar (`observability/telemetry.py`, `metrics.py`,
    `BDDK_TELEMETRY_*`).
  - Benchmark/uzman değerlendirme paketi (`benchmark/`, `data/`, `anthropic`
    bağımlılık grubu) ve ilgili testler.
  - `docs/evidence/` altındaki onarım makbuzları, kurtarma kayıtları ve
    tek kullanımlık onarım scriptleri (`rebuild_mevzuat_from_pdf.py`,
    `add_kgk_tms_12.py`); testlerin kullandığı iki dosya `tests/fixtures/`
    altına taşındı. Tarihli planlama belgeleri (ROADMAP, GAP_REGISTER,
    SECURITY_REVIEW, ARCHITECTURE, TESTING_AND_EVALUATION_STRATEGY,
    CORPUS_GOVERNANCE, LEGACY_DATABASE_UPGRADE, ADMIN_UPLOAD_ADMISSION*)
    kaldırıldı.
  - Hukuki durum katmanı: `resolve_regulation_status`, `get_amendment_chain`
    ve `get_cross_references` araçları, `bddk_mcp/regulatory/`, `citations.py`
    (Citation v1), `get_document_section`'ın `as_of` parametresi ve
    `search_document_sections`'ın `expand_references` parametresi. Bu
    tabloları dolduran hiçbir üretim yolu yoktu; `seed_data/` ile kurulan
    veritabanında araçlar her soruya "doğrulanmış veri yok" dönüyordu.
    `quotation` (alıntıyı kayıtlı metinde harfi harfine doğrulama) kaldı.
    `regulatory_*` tabloları ve `regulatory_validated_*` görünümleri şemada
    (v0004, v0006, v0009) kullanılmadan duruyor; `document_sections` sorguları
    artık atıf görünümüne katılmıyor.
- Yerel Compose topolojisi `db` + `bddk-init` + `bddk` servislerine indi;
  Railway ön-dağıtım komutu `migrate && bddk-seed import --reindex-existing`.
- Değişmeyen: 14 genel araç, HTTP/JWT taşıma sözleşmesi, migration kayıt
  defteri, korpus artefaktları.

### Kaldırıldı — banka üretim hazırlığı katmanı (2026-11-08)

- Yakın vadede banka kurulumu planlanmadığı için şu parçalar kaldırıldı; hepsi
  Git geçmişinde duruyor (son hâlleri `e858590` commit'inde):
  - OpenShift başlangıç manifestleri ve çevrimdışı kabul kontrolü
    (`deploy/openshift/`, `deploy/openshift-overlays/`,
    `bddk_mcp/openshift_acceptance.py`) ile CI'daki Kustomize adımı.
  - Yedekten geri yükleme tatbikatı (`bddk_mcp/operations/`,
    `scripts/recovery_drill.py`, `docs/RECOVERY_DRILLS.md`). Graf testinin
    kullandığı saklı nesil mühür sorgusu test dosyasına taşındı. Geçmiş tatbikat
    kanıtları `docs/evidence/` altında kalır.
  - Operasyonel hedefler sözleşmesi (`bddk_mcp/operational_objectives.py`,
    `docs/decisions/`).
  - Supply-chain kanıt hattı (`supply-chain/`,
    `.github/workflows/supply-chain.yml` ve scriptleri). Depo artık SBOM,
    imaj taraması ve provenance kanıtı üretmez.

### Kaldırıldı — eski şema kabul yolu (`--adopt-legacy`)

- Kayıt defteri olmayan ön-v0001 veritabanlarını sisteme alan
  `bddk-mcp migrate --adopt-legacy` bayrağı ve `bddk_mcp/migrations/legacy.py`
  kaldırıldı; bu şekilde bir veritabanı artık kullanılmıyor. Kayıt defteri
  olmayan bir şema normal migration'da reddedilip geri alınmaya devam eder
  (yeni test: `test_migrate_refuses_an_unmanaged_schema_without_a_ledger`).
  v0003'teki `bddk_meta.legacy_schema_adoptions` tablosu denetim geçmişi olarak
  kalır.

### Güvenlik — bağımlılık ve temel imaj

- `fsspec` 2026.2.0 → 2026.9.0 (`uv.lock`; GHSA-27vj-qcqg-25rc 2026.6.0'da kapanıyor). Yalnızca bu paket yükseltildi.
- Dockerfile temel imajı aynı etiketin (`python:3.13.16-slim-trixie`) güncel derlemesine sabitlendi (`sha256:70729b46…`); iki imaj arasındaki tek paket farkı `libpcre2-8-0` 10.46-1~deb13u2 → deb13u3 (CVE-2026-103111 düzeltmesi).
- İmaj sertleştirildi: sunucunun hiç kullanmadığı terminal, oturum açma, mount ve Perl paketleri (`util-linux`, `mount`, `login`, `bsdutils`, `ncurses`, `readline`, `bash`, `perl-base` ve bağlı kütüphaneler) Dockerfile'da kaldırıldı. `sh`, coreutils ve findutils kaldı (Railway başlatma komutunu `sh -c` ile sarar). CI'daki embedding duman testi, aynı kaldırma adımı uygulanmış yerel bir arm64 test imajında iki kullanıcı kimliğiyle de geçti. Bu imaj önceki temel imaj ve kilit dosyasıyla kuruldu; son Dockerfile'ın uçtan uca doğrulaması CI'daki amd64 derlemesinde yapılacak.
- Güvenlik istisnaları 53'ten 13'e indi. 42'si kaldırılan paketlerle, biri temel imaj güncellemesiyle ortadan kalktı. Kalan 13 bulgu Debian'ın henüz düzeltmediği çekirdek kütüphanelerde: glibc, GCC 14 çalışma kütüphaneleri (yeni CVE-2026-95619 dahil), `libacl1` ve `zlib1g`. Bu 13 istisna yeni Dockerfile hash'ine bağlandı, sahibin kararıyla 15/11/2026'ya kadar (30 gün) yenilendi ve banka incelemesini bekliyor. amd64 temel imaj taraması (Grype 0.115.0, veritabanı 16/10/2026) bu 13 kayıtla birebir eşleşiyor. Python bağımlılıklarında High/Critical bulgu yok.
- Sır istisnaları 101 kayıt (README'deki 99 sayısı, belge 943'ün iki `version_key` özetini saymıyordu). Her satır kayıtlı commit'inde yeniden okundu ve gizli bilgi olmadığı doğrulandı; dalların artık erişmediği beş commit GitHub'dan SHA ile çekildi. Yerel Gitleaks 8.30.1 tüm-tarihçe taraması 96 bulgu buldu; hepsi istisna kapsamında. Bu geçişin değişiklikleri commit edilmiş gibi tarandığında yeni bulgu çıkmadı. Süreler 15/11/2026'ya kadar bir kez (30 gün) yenilendi.

### Düzeltildi — 2026-10-16 belge kalite geçişi (297 belge)

- Motor etiketleri zaten 319/319 "clean" idi; asıl hatalar sınıf taramasıyla bulundu ve resmî kaynağa (PDF/RG) göre düzeltildi: cp1254 C1 karakterleri, `Đ`→`İ` gibi yanlış kod çözümleri, iki yana yaslı satırlarda karışan kelime sırası, düzleşmiş tablolar, sayfa numarası/antet artıkları, cümle ortasında bölünmüş paragraflar, yapışık dipnot işaretleri ve formül değişkenlerinin alt/üst simgeleri (ör. `VFi` → `VF$_{i}$`), eksik maddeler (`mevzuat_21425` MADDE 10–12) ve kod bloğu gibi görünen girintili paragraflar.
- `mevzuat_21194` (İDD Tebliği): KOBİ korelasyon formülü, fıkrayı değiştiren 14/3/2018 tarihli RG 30360 Tebliği'nin kendi görüntüsünden aktarıldı; kayıtlı formül (`max[S, 5]`, `/36`) ne 2015 aslı (`max{4, S}`, `−4`, `/36`) ne de değişiklikti. Konsolide metin aynı fıkranın açıklamasında 2016 (RG 29599) metnini bırakmıştı; açıklama da RG 30360'tan birebir alındı. RG 29599, 30360 ve 30742 ile değişen diğer bütün hükümler konsolide metinde doğru bulundu.
- `1296` (2025/1 sayılı Genelge) aynı adresteki güncel resmî PDF'e getirildi: Kurul Kararı 20/8/2026-11559 ile katılma hesabı kaynaklı pozisyonlar %100 → %80, tarih "29/05/2025". Tek boşluklu metindeki "Yönetmelik EK-2’de yer alan formüllerde" ifadesi başka bir yönetmeliğin formüllerine atıftır; sahip onayıyla kalite politikası `markdown-quality-assessment-v6` bu incelenmiş ifadeyi formül-atıf kuralının dışında tutar (politika kimliği değiştiği için sürüm yayımında yeniden indeksleme gerekir).
- `mevzuat_19498` (Likidite Karşılama Oranı Yönetmeliği): Madde 9'un atıf yaptığı Ek-1 ve Ek-2 bildirim cetvelleri (dikkate alınma, çıkış ve giriş oranları) korpusta yoktu; içe aktarıcı resmî ek arşivindeki yalnızca .docx dosyasını okuyordu. İki Excel eki resmî arşivden (`7.5.19498-ek.zip`) tablo olarak eklendi; 628 ve 634 hücrenin tamamı sırasıyla doğrulandı. Ek-2'deki konsolide oranlar Ek-1'den farklıdır (ör. zorunlu karşılıklar %50). 69 mevzuat belgesinin ek arşivleri tarandı; eksik ek başka belgede yok.
- Düz metin formüller (1288, `mevzuat_21195`, `mevzuat_39158`, 19498 Ek-3) resmî kaynak satırlarıyla karşılaştırılarak LaTeX'e çevrildi; formülden söz edip formül-farkında olmayan belge kalmadı.
- Bölüm ayrıştırıcısı `turkish-regulatory-sections-v9`: uzun tireli (`EK–1`) ve Markdown başlıklı (`## EK-1`) ek başlıklarını tanır; 1305, `mevzuat_20029`, `mevzuat_21192` ve `mevzuat_21194`'te son madde artık ekleri yutmuyor. Noktalı biçim (`İlke 6.`, `EK 1.`) bilerek kapsam dışı: genel olarak tanınması 945/946'da numaralı paragraf bölümlerini siliyordu.
- Güncellik kontrolü (16/10/2026): 69 mevzuat.gov.tr belgesi bugünkü resmî PDF'lerle sözcük ve sayı düzeyinde karşılaştırıldı; 8 Nisan–16 Ekim 2026 arasındaki 192 günlük Resmî Gazete fihristi (4 mükerrer dahil) korpus mevzuatını değiştiren düzenleme için tarandı. Bulunan tek değişiklik (RG 30/4/2026-33239, `mevzuat_16290`) korpusta zaten işli. Kayıt: `docs/evidence/document-repairs/quality-pass-2026-10-16/currency/check-2026-10-16.json`.
- Belge başına SHA-256 makbuzları, temel (baseline) belge seti, araçlar ve spec'ler: `docs/evidence/document-repairs/quality-pass-2026-10-16/`. Yeni corpus kapsam kimliği `bddk-job-corpus-quality-pass-local-v11-2026-10-16` bölüm ayrıştırıcısı v10 ile chunk dosyası yeniden üretildikten sonra sahip tarafından 18/10/2026'da yeniden imzalandı (manifest sha `99997032…`); benchmark veri seti `0.1.0-draft.11` olarak bu manifeste bağlandı. #178 ile birleştirildi ve 18/10/2026'da Railway geliştirme/önizleme servisine dağıtıldı (tek seferlik `--force`, #179 ile geri alındı); yönetişimli staging ve aktivasyon yapılmadı. İçe aktarmadan önce Railway veritabanında 943'ün hukuki sürüm paketine ait 111 doğrulanmış hükmün v10 bölüm bağlantıları, sahip onayıyla ve yedeklenerek temizlendi; paket v11 metnine göre yeniden üretilmeden bağlantılar geri kurulmamalı.
- Kalite taraması: `c1_control_char` SQL sinyali eklendi; `camelcase_concat` ve formül-atıf sinyalleri artık incelenmiş tanımlayıcıları bilen belge değerlendirmesinden sayılıyor.

### Düzeltildi — bölüm ayrıştırıcısı v10 ve kalite politikası v7 (17/10/2026)

- Formül sınırı: bölüm sonundaki formül ve denklem satırları (`$$`, LaTeX komutları, ` = ` içeren satırlar) artık "sonraki maddenin başlığı" sanılıp kırpılmıyor. 7 belgede 44 bölüm formülünü geri aldı: 1312 madde 39'un formülü hiçbir bölümde değildi, 1313'te bazı fıkralar yarım kalmış bir `$$` ile bitiyordu.
- Kalite politikası `markdown-quality-assessment-v7` (sahip onaylı): aynı belgedeki başka bir madde, fıkra veya eke yapılan 10 formül atfı (1312, 1313, `mevzuat_19498`, `mevzuat_20029`) belge bazında incelenmiş atıf olarak formül-atıf kuralının dışında tutulur. Her atfın gösterdiği formülün belgede bulunduğu `docs/evidence/document-repairs/quality-pass-2026-10-16/policy/internal-formula-references.json` kaydındadır; 1312'deki atıf taslağın kendi numaralandırmasıyla 40. maddeyi gösterir, formül taslağın 38. maddesindedir. Bölüm düzeyindeki formül notu 27'den 1'e indi; kalan tek not 20.000 karakter sınırında kesilen `mevzuat_21192` EK-4'tür ve kesilme notuyla gelir.
- Araya eklenen maddeler kendi bölümüdür: `Madde 66/A` kayıtta `madde 66/a` olur (10 belgede 32 madde; `mevzuat_6362`'de 13). Önceden üst madde (ör. `mevzuat_5411` madde 66) eklenen maddenin metnini de taşıyordu. `EK MADDE N` yeni `ek_madde` türüdür (`mevzuat_5411`, `mevzuat_38568`). 1230'un `MADDE N. –` biçimi (27 madde, 3 geçici madde), `GEÇİÇİ MADDE` (`mevzuat_19864`), `GEÇİCİMADDE` (`mevzuat_10735`), tiresiz `MADDE 16 (1)` (1313) ve 947'nin noktalı `İlke N.`/`EK N.` başlıkları tanınır. Noktalı biçim yalnızca belgede iki noktalı bir ilke başlığı da varsa sayılır; 945/946 gibi numaralı paragraf gövdeli rehberler değişmez.
- Kimlik almayan sınırlar: `MADDE 146 ila 149` notu (`mevzuat_6362`), kanun ekleri `(1) SAYILI LİSTE` / `(I) SAYILI CETVEL` (`mevzuat_6362`, `mevzuat_5411`) ve taslakların `GENEL GEREKÇE` bölümü önceki maddeyi kapatır ve gövde olarak aranır. Önceden `mevzuat_5411` madde 171 cetveli yutup 20.000 karakterde kesiliyordu; 10 taslakta son madde gerekçeyi hüküm metni gibi taşıyordu.
- Sahte kimlikler kaldırıldı (23 bent, 6 fıkra, 1 madde): satır kaymasıyla yeni satıra düşen atıflar ("… 7 nci maddenin⏎(2) numaralı fıkrası"), "(c) bentleri", "(g) sütunu", "(a) ile (e)" gibi açıklamalar, Roma rakamlı "(i)/(ii)" alt listeleri, kanun eki başlıkları ve 1230'da başka bir kanundan alıntılanan "Madde 44". 1230 madde 20 son cümlesini geri aldı; mülga tek satırlık maddeler (ör. `mevzuat_5411` madde 72) artık sonraki maddenin başlığını taşımıyor; EK tablolarının son satırları ve kısaltma listeleri eklerinde kalıyor.
- Sorguda `madde 66/A`, `madde 66A` ve `66/A. madde` harfli maddeye; `geçici madde N` `gecici_madde`'ye, `ek madde N` `ek_madde`'ye çözülür. Önceden üçü de sessizce başka bir maddeyi döndürüyordu. `section_ref` artık harfli maddeyi (`66/A`) ve tek harfli bendi (`a`, `ç`) kabul eder; ayrıştırıcı, girdi sözleşmesi ve sorgu aynı `canonical_section_ref` biçimini kullanır. Hukuki atıf eşleşme profili `turkish-legal-reference-bypass-v2` oldu. Davranış notu: `madde 7/a` artık araya eklenen 7/A maddesi olarak okunur; belgede böyle bir madde yoksa yanıt "istenen hüküm bulunamadı" uyarısıyla döner, madde 7 sessizce verilmez.
- CI: hazır Kustomize'ı daha yeni olan GitHub çalıştırıcılarında OpenShift kabul testleri artık yalnızca sabit Kustomize v5.8.1 varken çalışır; zorunlu kol (`BDDK_REQUIRE_KUSTOMIZE=1`) hiç atlamaz.
- Etki (v9'a göre): 35 belgenin bölümleri değişti; bölüm sayısı 8.350 → 8.415, chunk sayısı 13.552 → 13.604. 60 madde, 14 ilke, 5 geçici madde, 2 ek madde ve 2 ek yeni bölüm oldu; benchmark'ın dayandığı 18 bölümün içeriği değişmedi. PostgreSQL şema değişikliği yoktur. Ayrıştırıcı, kalite ve atıf eşleşme profilleri değiştiği için yayında yeniden indeksleme gerekir.

### Değiştirildi — arama gecikmesi, test süresi ve imaj boyutu

- Belge kalite değerlendirmesi (`assess_markdown_quality`) metin, belge kimliği ve kayıt defteri
  girdisine göre bellekte önbelleğe alınır; hibrit aramanın yerel medyan gecikmesi 389 ms'den
  yaklaşık 50 ms'ye indi. Bölüm sorguları belgenin tam gövdesini satır başına taşımaz; gevşek
  bölüm araması kaynak aralığını yalnızca son isabetler için getirir. Sonuçlar ve retrieval
  profil hash'i değişmez.
- Gömme modeli süreç başına bir kez yüklenir; Postgres test süiti yerelde 10,5 dakikadan
  2 dakikaya indi, CI'da aynı etki beklenir.
- Dockerfile sahiplik ve izin ayarlarını dosyaları oluşturan katmanların içinde uygular; ayrı
  `chgrp/chmod` katmanı tüm ağacı kopyalayarak imajı ikiye katlıyordu (14,2 GB → 7,23 GB,
  izin eşliği doğrulandı). `supply-chain/policy.json` içindeki Dockerfile hash'i buna göre
  güncellendi.

### Değiştirildi — lisans

- Lisans MIT'den [PolyForm Noncommercial 1.0.0](LICENSE)'a değiştirildi (SPDX `PolyForm-Noncommercial-1.0.0`; `pyproject.toml` ve NLI veri seti üst verisi güncellendi). Bankalar, finansal kuruluşlar ve diğer şirketler dahil her türlü ticari kullanım, telif hakkı sahibinden ayrı yazılı lisans alınmadan yasaktır. README'ye ticari lisans iletişim satırı eklendi. GitHub deposu 2 Ekim 2026'da private yapıldı.
- `aa62301` commit'i ve öncesi sürümler MIT kapsamında yayımlanmıştır; bu izin yalnızca o sürümler için geçerliliğini korur. Hukuki inceleme henüz yapılmadı (`docs/LICENSING_AND_PROVENANCE.md`, GAP LIC-001).

### Düzeltildi — resmî PDF'ten yeniden kurulan yirmi mevzuat metni

- Metin çıkarımı (markitdown) iki yana yaslı satırlardaki kelimelerin sırasını bozmuş, tablo hücrelerini dağıtmış ve resim olarak basılmış formülleri düşürmüştü. Yirmi mevzuat.gov.tr metni resmî PDF'lerinden baştan kuruldu ve her sayfası PDF ile gözle karşılaştırıldı: on altı yönetmelik (`mevzuat_22599`, `16071`, `39171`, `40203`, `40519`, `20645`, `10522`, `38416`, `10731`, `42359`, `38568`, `23228`, `11203`, `10746`, `38797`, `42628`), bir tebliğ (`mevzuat_11201`) ve üç kanun (Bankacılık Kanunu `mevzuat_5411`, Sermaye Piyasası Kanunu `6362`, Banka Kartları ve Kredi Kartları Kanunu `5464`). Örnek: Karşılık Yönetmeliği Madde 6/5'in ortası kayıptı.
- Araç: `scripts/rebuild_mevzuat_from_pdf.py`. Tablolar ve formüller dışındaki metin PDF metin katmanıyla harfi harfine aynıdır; her tablo, yerini aldığı PDF satırlarının kelimeleriyle denetlenir. Her belgenin değişen bölümleri `docs/evidence/document-repairs/mevzuat_<id>.json` içinde listelenir; resmî metindeki yazım tuhaflıkları düzeltilmeden korunur ve aynı yerde kayıtlıdır.
- BHFOR Yönetmeliği'nin (`mevzuat_42628`) 34 formül resmi gözle okunarak LaTeX'e çevrildi (`native-sources/mevzuat_42628-formulas.json`). Bu bir asistan okumasıdır; resimlerin metin katmanı olmadığından makineyle doğrulanamaz.
- Kanunlar ve tebliğ için mevzuat.gov.tr sabit PDF sunmuyor; kaynak, her istekte yeniden üretilen güncel konsolide metin PDF'idir. İncelenen kopyalar `native-sources/<n>-generated.pdf.gz` olarak saklandı.
- Bölüm dizini artık madde numarasından hemen sonra gelen dipnot işaretini tanıyor (`MADDE 7$^{(1)}$ –`); bu maddeler dizinden düşmüyor.
- Corpus kapsam beyanı yeni bir kimlikle (`…-pdf-rebuilds-local-v10-2026-10-02`) güncellendi. Yayına alınmadı (staging/aktivasyon yok). Bu bir teknik doğrulamadır, hukuki onay değildir.

### Eklendi — KGK TMS 12

- Corpus'a KGK'nın "TMS 12 Gelir Vergileri" standardı (`kgk_tms_12`) eklendi. Kaynak, KGK'nın 2026 Mavi Kitap PDF'idir; bir kez elle indirildi ve `scripts/add_kgk_tms_12.py` ile SHA-256 kontrolüyle çıkarıldı. kgk.gov.tr canlı erişim izin listesine eklenmedi.
- Yeni kategori: `Muhasebe Standardı`. Arama araçlarında bu kategoriyle filtrelenebilir.
- Standart paragraf numaralarıyla değil metin pencereleriyle dizinlenir; "paragraf 24'ü getir" biçimli bölüm çağrısı henüz yoktur. Yürürlük durumu modellenmez.
- Corpus kapsam beyanı KGK kaynak sınıfını içerecek şekilde güncellendi ve yeniden imzalandı.

### Değiştirildi — giriş sayfaları

- `README.md` ve `README.en.md` genel banka kullanıcısı için baştan yazıldı. Aynı iskelet; biri Türkçe, biri İngilizce. Operatör prosedürü `docs/DEPLOYMENT.md` içinde kalır.
- `docs/DEPLOYMENT.md` içindeki Ağustos 2026 yeniden imzalama notu kaldırıldı. Güncel corpus kimliği `docs/STATUS.md` dosyasına bırakıldı.
- Belge indeksi ve depo yapısı, İngilizce dosyayı artık ayrı işletme kılavuzu diye tanıtmaz.

### Düzeltildi — yetkilendirme, corpus bütünlüğü ve veri işleme

- Uzak yönetim konsolu bearer token ve oturum girişinde yapılandırılmış tüm
  JWT scope'larını zorunlu tutar. `/health/ready` veritabanına erişilemiyorsa
  veya kontrol zaman aşımına uğrarsa `503` döndürür.
- Şema v11, ilişki grafını corpus epoch'una, release fingerprint'ine, yayın
  kilitlerine, typed retention'a ve recovery envanterine ekler. Migration ve
  `deploy/postgres/02_grants.sql` sonrasında corpus yeniden doğrulanıp stage
  edilmeli ve yeni istek aktive edilmelidir; önceki aktivasyonlar ve bekleyen
  istekler geçersizleşir. Yeni retained generation'lar 18 ilişki içerir;
  eski 17 ilişkili mühürler korunur. Seed artifact biçimi değişmez.
- Gzip HTTP yanıtlarının ikinci kez açılması önlendi; açılmış içerik için
  boyut sınırı korunur. OCR event loop dışında, syncer başına tek işçiyle
  çalışır; iptal edilen iş, işçi tamamlanmadan lease'i bırakmaz.
- Haftalık bülten trend ve karşılaştırmalarında eksik veya geçersiz gözlemler
  sıfıra çevrilmez; yetersiz seri hata olarak bildirilir.

### Sadeleştirildi — kullanılmayan kod ve istemci tekrarları

- Kullanılmayan task/backfill alanları ve sync metadata metotları kaldırıldı.
  MCP kontrol script'leri mevcut resmi SDK'yı, indirme kontrolleri ortak HTTP
  doğrulamasını, dosya hash'leri ve sıralı tekilleştirme standart kütüphaneyi
  kullanır; yeni bağımlılık eklenmedi.

### Eklendi — uzaktan yönetim konsolu (JWT)

- `bddk-mcp admin-ui` loopback dışı bind'i `BDDK_ADMIN_REMOTE_ENABLED=true` ve
  tam JWT (`bddk.operator` scope, Host/Origin allowlist) ile kabul eder.
  Tarayıcı `/login` üzerinden HttpOnly çerez koyar; `Authorization: Bearer`
  de geçerlidir. Kimlik doğrulamasız uzak bind ve `BDDK_HTTP_ALLOW_UNAUTHENTICATED`
  reddedilir. Mağaza hataları artık istisna metnini yüzeye çıkarmaz.

### Kaldırıldı — kullanılmayan ağırlık

- `uvloop` ve doğrudan `pillow` bağımlılıkları; Hugging Face Spaces Dockerfile'ı;
  tarihli `TARGET_ARCHITECTURE` / `REPOSITORY_REVIEW` / `EXECUTIVE_SUMMARY`
  örtüleri; üretim paketinden `InMemoryJobRepository`; `BddkVectorStoreError`.
- `BDDK_AUTO_SYNC` artık yapılandırma sabiti değil; `true` serving'de hâlâ reddedilir.

### Düzeltildi — section search kesikleri ve sızan madde başlıkları

- `search_document_sections` artık 220 karakterlik baştan kesik önizleme yerine
  sorguya hizalı 2000 karakterlik alıntıyı metin olarak döndürür; limit rakamları
  (`%15` vb.) kesilmez.
- Filtresiz section araması iç içe `fikra`/`bent` satırlarını atlar; tam madde
  metni öne çıkar. `section_type=fikra` hâlâ çalışır.
- Section parser `turkish-regulatory-sections-v6`: sonraki maddenin kısa başlığı
  ve PDF satır artıkları önceki maddenin gövdesinden budanır. Mevcut
  `document_sections` satırları için `scripts/reindex_document_sections.py --execute`
  gerekir (`bootstrap --reindex-existing` vektörde zaten olan belgeleri atlar).

Bu bölüm `main` üzerindeki `5684a34` tabanından başlayıp
`codex/roadmap-v5.0.1` dalında commitlenmiş çalışmaları, 16 Temmuz 2026 tarihli
şema-v8 kod doğrulama noktası `7cd6242` ve operasyon/recovery belge noktası
`83d31a4` dâhil olmak üzere kapsar. Buradaki maddeler yayımlanmış sürüm
taahhüdü veya banka üretim kabulü değildir.

### Eklendi — section parser v5 ve loopback yönetim konsolu (2026-08)

- Section parser `turkish-regulatory-sections-v5`'e yükseltildi (#135, #136):
  tire ile numaralanmış paragraflar (`paragraf` section tipi) ve geç annex
  başlıkları arkasındaki gövdeler artık indekslenir; numaralı-paragraf Rehber
  ve Genelge belgeleri bölüm bazında erişilebilir. Parser sürümü retrieval
  profile kimliğinin parçası olduğundan bu değişiklik imzalı corpus'un
  yeniden üretilip yeniden imzalanmasını gerektirir (gap register CUR-018).
- Salt-okunur, yalnız loopback'e bağlanan operatör konsolu eklendi
  (`bddk-mcp admin-ui`, `bddk_mcp/admin/`; #125). Loopback dışı bind
  konfigürasyon hatası olarak reddedilir; konsol hiçbir deployment
  manifest'inin parçası değildir.

### Düzeltildi — banka teslimat denetimi bulguları (2026-08-26)

- Kurum dizini, duyuru ve haftalık bülten snapshot araçları ağ/upstream
  hatasını artık boş sonuç ("NO RESULTS") olarak sunmuyor; toplam başarısızlık
  `[ERROR:UPSTREAM_FETCH_FAILED] retryable=true` olarak yüzeye çıkar, kısmi
  başarısızlık uyarı satırı ekler, `get_regulatory_digest` erişilemeyen
  bölümleri açıkça işaretler ve `check_bddk_updates` boş (yanlış) baseline
  kaydetmez. Erişilemeyen upstream'de seri sayfa/kategori döngüleri hızlı
  başarısız olur.
- Egress allowlist'ini atlayan kullanılmayan `core/utils.py` HTTP yardımcıları
  silindi; geriye kalan tüm giden istekler ya `core/outbound_http.py` sınırından
  ya da `ingest/doc_sync.py` içindeki eşdeğer sınırlı akış yolundan geçer
  (exact-host allowlist, redirect yeniden doğrulama, boyut sınırları).
- Model varlıkları startup'ta doğrulanır: `HF_HUB_OFFLINE` altında
  `BDDK_EMBEDDING_MODEL_PATH` zorunludur ve `BDDK_RERANKER=true` yerel model
  yolu olmadan başlatmayı reddeder (ilk aramada indirme hatası yerine).
  `BddkApiClient` artık varsayılan olarak canlı cache doldurmayı reddeder
  (`allow_live_population=False`).
- `pdf2image` yalnız GPU OCR yolunda kullanıldığından `gpu` bağımlılık
  grubuna taşındı; serving imajı poppler gerektiren bağımlılık taşımaz.
- `railway.toml` onarıldı (gerekli HTTP-policy değişkenleri belgelendi,
  `/health/ready` healthcheck ve `--require-verified-signature` eklendi,
  kullanılmayan volume kaldırıldı) ve ölü `Procfile` silindi; Railway/Spaces
  banka yolu dışında geliştirme/önizleme profilleri olarak işaretlendi.
- `deploy/openshift/README.md` şema anlatımı v8'den güncel v10'a düzeltildi ve
  runbook'un başına fail-closed tuzak listesi eklendi: varsayılan sıfır-egress
  render'ı, canlı araçlar için banka proxy'sinde hostname bazlı
  bddk.org.tr/mevzuat.gov.tr whitelist gerekliliği ve bank-bootstrap
  overlay'inin measured-freshness kapısı.
- Compose'a CI eşleniği `bddk_test` fixture'ını kuran `bddk-test-db` servisi
  eklendi (lokal `postgres` işaretli testler sessizce skip olmuyor) ve
  teslim edilen kimlik doğrulamasız uzak public profili uçtan uca çağıran
  resmi-istemci testi eklendi.
- Corpus manifest'ini sonuçlandırıp imzalayan sahip yardımcı script'i eklendi
  (`scripts/sign_corpus_manifest.py`): yanlış anahtar ve artifact drift'inde
  imzalamayı reddeder, imzayı yazmadan önce yeniden doğrular.

### Değiştirildi — banka sunucusu migrasyonu ve Keycloak'ın kaldırılması

- MCP sunucusu banka sunucularına taşınırken kullanıcıya dönük Keycloak/OAuth
  katmanı kaldırıldı: departman kullanıcıları (yaklaşık 25 kişi) Open WebUI
  önyüzüne Microsoft (Active Directory) hesaplarıyla LDAP üzerinden giriş
  yapar; önyüz MCP public profiline banka ağı içinde doğrudan,
  `BDDK_HTTP_ALLOW_UNAUTHENTICATED=true` ile bearer token olmadan bağlanır.
  Erişim denetimi ağ izolasyonuna (Route/ingress erişim kısıtları, exact
  Host/Origin allowlist'leri ve NetworkPolicy'ler) devredildi.
- `deploy/keycloak/` (realm, rebuild ve probe araçları) silindi.
- `deploy/open-webui/` sadeleştirildi: MCP OAuth token-refresh yaması, yamalı
  imaj build'i ve ilgili testler kaldırıldı; compose artık digest ile
  sabitlenmiş upstream imajı LDAP yapılandırması ve kapalı self-signup ile
  çalıştırır.
- OpenShift starter'ında public ConfigMap'ten tüm `BDDK_JWT_*` anahtarları
  kaldırılıp `BDDK_HTTP_ALLOW_UNAUTHENTICATED: "true"` eklendi; JWT sözleşmesi
  yalnız operator profilinde kaldı (uygulama, operator profilinin loopback
  dışı kimlik doğrulamasız çalışmasını zaten reddeder). Offline preflight
  sözleşmesi, kabul örnek girdileri ve testler buna göre güncellendi; public
  runtime için IdP/JWKS egress'i artık zorunlu değil, aksine yasak.

### Eklendi — repository bakımı

- GitHub issue formları, pull-request şablonu, CODEOWNERS, `SECURITY.md` ve
  `CONTRIBUTING.md` eklendi.
- Dokümantasyon için tek bir indeks, güncel repository durum sayfası ve mevcut
  dizin yerleşimini açıklayan yapı rehberi eklendi; tarihsel incelemeler güncel
  çalışma sözleşmesinden açıkça ayrıldı.
- `seed_data`, evidence JSON, lock file ve binary fixture sunumu
  `.gitattributes` ile sınıflandırıldı.
- Repository kökü, doküman linkleri, issue-form YAML'ları, sürüm eşleşmesi ve
  governance dosyalarını doğrulayan otomatik hygiene kontrolü CI'a eklendi.
- Haftalık Python ve GitHub Actions güncellemelerini gruplayan Dependabot
  politikası eklendi; merge sonrası branch silme repository ayarıyla branch
  birikiminin tekrar oluşması önlendi.
- Açık dependency uyarılarını gidermek için kilitli `setuptools` 84.0.0 ve
  `torch` 2.13.0 sürümlerine yükseltildi; minimum build/GPU gereksinimleri bu
  güvenli tabanlara çekildi.

### Eklendi — MCP ve uygulama yaşam döngüsü

- Tek kaynaklı MCP araç kayıt sistemi eklendi. Güncel sözleşme 17 public araç
  ve operator profilinde bunlara eklenen 14 araç olmak üzere toplam 31 aracı
  açıkça tanımlar.
- Public ve operator çalışma profilleri ayrıldı; operator araçları public
  süreçte kaydedilmez.
- Araçların `readOnlyHint`, `destructiveHint`, `idempotentHint` ve
  `openWorldHint` risk açıklamaları merkezi kayıt sistemine bağlandı.
- FastMCP'nin varsayılan olarak görmezden geldiği bilinmeyen girdi alanları
  `extra="forbid"` ile reddedilir hâle getirildi.
- Resmî MCP istemcisiyle stdio ve Streamable HTTP üzerinde initialize,
  `tools/list`, çağrı, hata ve kapanış akışlarını sınayan sözleşme testleri
  eklendi.
- `bddk://corpus/active-release` adlı tek MCP resource'u eklendi. Bu geliştirme
  noktasında MCP prompt tanımı yoktur.
- Kurulu paketten çalıştırılabilen `bddk-mcp` ve `bddk-seed` konsol girişleri,
  ayrı migrate/bootstrap komutları ve açık uygulama yaşam döngüsü eklendi.
- Liveness ve readiness uçları ile veritabanı hazırlık kontrolleri eklendi;
  serving süreci artık migration, seed import veya embedding backfill yapmaz.
- Public local-corpus çağrılarının aynı aktif release kimliği altında başlayıp
  bitmesini doğrulayan corpus-serving lease/guard katmanı eklendi.
- Public araçların yalnız seçilmiş corpus kapsamını temsil ettiği ve eksik
  sonucun “mevzuat yoktur” anlamına gelmediği kullanım sınırları dokümante
  edildi.

### Eklendi — düzenleyici çapraz referans grafı

- `regulatory_relations` tablosu eklendi (migration `v0009`): sekiz onaylı
  ilişki türü (`amends`, `repeals`, `replaces`, `consolidates`, `implements`,
  `cites`, `defines`, `exception_to`), türetilmiş `rel_sha256` kimliği, kanıt
  referansı ve inceleme (validation) kolonları ile immutable-or-identical
  yazım disiplini.
- Serving profillerinin okuduğu üç güvenlik-bariyerli görünüm eklendi:
  `regulatory_validated_relations`, `regulatory_validated_legal_versions`,
  `regulatory_validated_legal_events`. Doğrulanmamış veya fixture-artifact'lı
  satırlar hiçbir çalışma kimliğine sunulmaz.
- Türkçe mevzuat metninden deterministik (regex tabanlı, LLM'siz) aday kenar
  çıkarımı eklendi; belirsiz hedefler fuzzy eşleme yerine
  `target_external_ref` olarak saklanır ve makine çıkarımı adaylar insan
  incelemesine kadar `unvalidated` kalır.
- İki yeni public MCP aracı eklendi: `get_amendment_chain` (doğrulanmış sürüm
  zinciri ve gelen değişiklik kenarları) ve `get_cross_references`
  (doğrulanmış çapraz referans komşuluğu). Public sözleşme 17 araca, operator
  toplamı 31 araca çıktı.
- `search_document_sections` aracına opsiyonel `expand_references` bayrağı
  eklendi: doğrulanmış kenarlar bir adım takip edilip ilişkili bölüm
  işaretçileri eklenir; içerik hiçbir zaman inline edilmez ve genişletme
  hatası düz aramaya geri düşer.

### Eklendi — güvenlik ve yetki ayrımı

- PostgreSQL için schema owner, ingestion, release verifier, release publisher,
  public reader, operator runtime ve telemetry writer sorumlulukları ayrı NOLOGIN rollerine
  ayrıldı; çalışma kimliğinin beklenen LOGIN/membership/effective privilege
  sözleşmesine uyduğu bağlantı açılışında doğrulanır.
- PostgreSQL bağlantılarında beklenen veritabanı/şema sahibi, ACL kaynağı,
  katalog bütünlüğü ve `sslmode=verify-full` koşullarını fail-closed doğrulayan
  kontroller eklendi.
- Uzak Streamable HTTP açılışı için exact Host, HTTPS Origin, asimetrik
  JWT/JWKS, profil-scope, istek gövdesi, hız ve eşzamanlılık sınırları eklendi.
  Güvenli uzak yapılandırma eksikse non-loopback açılış reddedilir.
- İlk gövde byte'ı, iki chunk arası ve toplam gövde okuma süresi ayrı
  sınırlandı; boş ASGI event'i ilk byte sayılmaz, aşırı uzun `Content-Length`
  güvenli biçimde reddedilir ve timeout sonrasında concurrency slot'u bırakılır.
- RFC 9728 protected-resource metadata ve uyumlu `WWW-Authenticate`
  challenge desteği eklendi.
- Dış HTTP erişimi için izinli hedef, redirect, DNS/IP, boyut ve zaman aşımı
  denetimleri içeren merkezi outbound katmanı eklendi.
- Normal loglarda araç girdi ve cevap metni kaldırıldı; korelasyon ve privacy-
  safe metadata varsayılan hâle getirildi. İçerik önizlemesi yalnız açık yerel
  debug tercihiyle kullanılabilir.
- Operator işlemleri privacy-safe, idempotent ve kalıcı PostgreSQL job
  kayıtlarına bağlandı; iptal, yeniden başlatma ve eşzamanlı corpus yazarı
  koordinasyonu eklendi.
- Migration, corpus mutation, release publication ve retention yollarına
  ayrı advisory-lock sözleşmeleri eklendi.
- Paket/image/model supply-chain kanıtı için secret tarama, SBOM, zafiyet
  politikası ve digest denetimi üreten CI yardımcıları eklendi.

### Eklendi — mevzuat modeli, arama ve atıf

- Canonical mevzuat pilot modeli eklendi: düzenleyici belge/instrument,
  hukuki sürüm, kaynak blob/artifact, kanıt, hukuki olay, durum iddiası,
  provision ve sürüm-provision ilişkileri ayrı varlıklar olarak tutulabilir.
- Belge indirme/extraction geçmişinden farklı, kanıta dayalı hukuki sürümleme
  modeli oluşturuldu; extraction snapshot'ı hukuki yürürlük kanıtı olarak
  yorumlanmaz.
- Doğrulanmış publication/effective-date/status kanıtı yeterli değilse cevap
  uydurmak yerine abstain eden `resolve_regulation_status` aracı ve en dar
  yetkili SECURITY DEFINER resolver eklendi.
- `Citation v1` eklendi. Normalized metindeki exact aralık, excerpt, artifact
  ve metin hashleri, canonical hukuki kimlik ve corpus release bağlarıyla
  yeniden kurulabilir atıf üretilebilir.
- Retained source byte, acquisition kaydı, sayfa metni/mapping ve Citation
  excerpt zincirini yeniden hashleyerek doğrulayan legal-release evidence
  kontrolleri eklendi.
- Exact kanun/madde referanslarını koruyan arama, belge alias çözümleme,
  section-aware/token-aware chunking ve hybrid sparse/semantic retrieval
  sözleşmeleri sertleştirildi.
- Retrieval profile; embedding modeli/revision, chunking ve arama ayarlarını
  hashlenebilir bir kimlikte topladı. Active release ile profile uyuşmazlığı
  fail-closed hâle getirildi.
- Belge kalite uyarıları ve structured retrieval cevapları genişletildi;
  model yönlendirmesi kanıt yokluğunu açıkça belirtmeye odaklandı.

### Eklendi — corpus yayınlama ve değişmez generation'lar

- İmzalı ve kapsamı tanımlı corpus manifesti; artifact üyeliği, hash,
  freshness politikası ve retrieval profile doğrulaması eklendi.
- Corpus'un 17 izlenen tablosu için deterministik state fingerprint ve mutation
  epoch oluşturuldu. İzlenen herhangi bir değişiklik aktif release görünümünü
  geçersiz kılar.
- Append-only corpus release ve activation kayıtları eklendi; başarısız veya
  yarım kalan yayın aktif kimliği değiştirmez.
- Şema v8 ile imza/corpus üyeliği doğrulaması `bddk_release_verifier`,
  aktivasyon ise `bddk_release_publisher` rolüne ayrıldı. Verifier manifest,
  doğrulanmış aynı imza byte'larının hash'i, signer, ölçülmüş freshness,
  retrieval profile, exact corpus state/epoch, verifier revision/image ve
  60–3.600 saniyelik TTL'yi append-only request'e bağlar.
- Publisher yalnız opaque, tek kullanımlık request ID alır; corpus, imza veya
  trust key görmeden expiry, reuse, readiness, epoch ve state yeniden
  doğrulandıktan sonra aktivasyon yapabilir. Eski direct-publication yetkisi
  v8'de bütün non-owner rollerden geri alınır.
- Trust key'in verilen veya resolve edilen yolu corpus root içinde kalıyorsa
  doğrulama reddedilir. İmza ikinci kez açılmaz; stage kanıtı Ed25519 ile
  doğrulanan exact byte dizisini kullanır. Uzun chunk/embedding işlemlerinden
  sonra freshness, stage transaction commit etmeden hemen önce tekrar sınanır.
- Verifier çıktısı request ve evidence hashleriyle birlikte content-free
  `verification_run_sha256` değerini de verir. Canonical receipt ancak reviewed
  manifest, exact detached-signature SHA, retrieval-profile SHA, verifier
  revision/image provenance'i, staged request kanıtı ve verification-run değeri
  birlikte saklanırsa yeniden hesaplanabilir; path-free CLI özeti tek başına
  tam audit export'u değildir.
- Şema v7 ile aktif release'in exact 17 tablo durumunu ayrı typed retained
  ilişkilere atomik olarak kopyalayan, envanterleyen ve mühürleyen immutable
  generation katmanı eklendi.
- Aynı state/profile'a ait farklı yönetişim release'leri için fiziksel veriyi
  çoğaltmadan ayrı release-binding oluşturulması sağlandı.
- Retained generation, release, seal ve activation kimlikleri birbirinden
  ayrıldı; v7 öncesi kanıtsız release'ler `legacy_v5_unretained` olarak açıkça
  etiketlendi.
- `bddk-mcp retain-corpus-generation` yalnız publisher kimliğiyle çalışan,
  MCP'ye açılmayan ve serving/activation durumunu değiştirmeyen yönetim komutu
  olarak eklendi.

### Eklendi — değerlendirme ve güven zinciri

- Phase 2 değerlendirmesi resmî MCP oturumuna ve oturum boyunca değişmeyen
  active corpus release/manifest kimliğine bağlandı.
- Tool-calling, answer-grounding, Citation, abstention ve corpus uyumluluğu için
  fail-closed benchmark kontrolleri genişletildi.
- Corpus, expert dataset, legal-curator attestation ve legal-release checkpoint
  olmak üzere dört ayrı imzalı kanıt katmanı tanımlandı.
- Beş release kimliğini, dört ayrı signer-owner kimliğini, rotation/revocation
  kurallarını, deployment scope'u ve zaman sınırlı reviewer-owner yetkisini
  bağlayan imzalı evaluation trust policy şema v2 eklendi.
- Legal checkpoint predecessor zinciri, exact signer fingerprint karşılaştırma,
  sealed evidence'in tek kez parse edilmesi ve retained page/excerpt kanıtı
  kontrolleri eklendi.
- Evaluation release preflight eklendi. Banka yetkilendirmesi ve insan
  incelemesi repository dışında kaldığında sonuç açıkça yetkisiz olarak işaretlenir.
- Eksik release kanıtıyla üretilen benchmark raporlarının “release sonucu”
  gibi görünmesini önlemek için `exploratory` etiketi eklendi.

### Eklendi — OpenShift, operasyon ve kurtarma

- Banka on-premises OpenShift hedefi için non-root public/operator workload,
  ayrı ServiceAccount/Secret, digest-only image, probe, resource,
  NetworkPolicy, service, Route ve service-CA başlangıç manifestleri eklendi.
- Migration, bootstrap, verify/stage ve request-ID activation dört ayrı Job'a
  ve veritabanı kimliğine ayrıldı. Activator'a corpus PVC veya trust Secret
  bağlanmaz. Bankaya özgü IdP, CA, registry, Route ve CNI değerleri
  örnek manifestlerde bilinçli olarak doldurulmadı.
- OpenShift kabul denetleyicisi; exact image/Secret/PVC/env/command envanteri,
  TLS/JWT/egress ve görev ayrımı kontrolleriyle eklendi.
- Availability, latency, source detection, publication freshness, corpus yaşı,
  RPO, RTO ve evidence retention ölçülerini içeren sürümlü operational-
  objectives sözleşmesi eklendi. Hedefler onaylanmadığında production
  eligibility fail-closed kalır.
- Backup, restore ve upgrade için guard token, disposable-target koruması,
  PostgreSQL araç zaman aşımı, cleanup ve source/restore fingerprint
  karşılaştırması içeren recovery workflow eklendi.
- Şema v7 için iki ayrı disposable PostgreSQL 17 cluster üzerinde gerçek
  `pg_dump`/`pg_restore` çalıştırıldı ve sansürlenmiş makine-okunur kanıt
  repository'de tutuldu.
- Güncel şema v8 için ikinci bir iki-cluster PostgreSQL 17.10 tatbikatı
  çalıştırıldı: kaynak ve restore edilen hedefte 53 yönetilen nesne, yedi LOGIN
  profili, iki staged request/binding, iki retained generation, aynı logical
  fingerprint ve aynı active release doğrulandı.

### Değiştirildi

- Paket sürümü `5.0.0`'dan `5.0.1`'e, desteklenen Python aralığı
  `>=3.12,<3.14` olarak güncellendi.
- Repository paket hiyerarşisi ve runtime bootstrap akışı tek canonical
  `bddk_mcp` paketi altında toplandı.
- Wheel/sdist üretimi, paket dışından kurulum testi ve package-data envanteri
  düzeltildi.
- Ana README Türkçe, `README.en.md` İngilizce kullanım belgesi olarak
  ayrıştırıldı; araç sayısı ve public/operator sınırı canonical registry ile
  eşleştirildi.
- Serving, migration, ingestion, publication, retention ve recovery adımları
  birbirinden ayrılmış lifecycle operasyonlarına dönüştürüldü.
- Corpus yazma yolları ortak bulk-write/transaction katmanında batch edilerek
  N+1 ve yarım yayın riskleri azaltıldı.
- Retrieval cevaplarının bir bölümü typed structured output ve ortak güvenli
  hata sözleşmesine geçirildi; henüz bütün 29 araca yayılmış değildir.
- Test ve dokümantasyon yüzeyi; architecture, target architecture, security,
  testing/evaluation, gap register, roadmap, deployment, recovery ve corpus
  governance belgeleriyle genişletildi.

### Düzeltildi

- Dokümante edilmiş stdio başlatıcısının tools olmadan ayağa kalkabilmesi
  giderildi; runtime tool registry bootstrap'a bağlandı.
- PostgreSQL pool bulunmadığında `document_health` içinde oluşan
  `UnboundLocalError` giderildi ve resmî MCP istemci regresyon testi eklendi.
- Strict local-corpus çağrısında release'in çağrı sırasında değişmesi veya
  corpus mutation sonrası eski release'in aktif görünmesi engellendi.
- Evaluation signer kimliklerinde canonical fingerprint karşılaştırması ve
  checkpoint predecessor doğrulaması düzeltildi.
- Legal evidence byte'larının birden çok kez farklı parse edilmesi ve excerpt
  kanıtının retained page ile bağ kurmaması giderildi.
- Benchmark ulaşım/kanıt hatalarının normal model cevabı gibi puanlanması
  fail-closed hâle getirildi.
- Migration/checksum/catalog readiness ile legacy şema adoption sırası
  sertleştirildi.
- Corpus-controlled trust anchor, doğrulama/hash arasındaki imza TOCTOU yarışı,
  stage öncesi freshness aşımı, slow-body ilk-byte bypass'ı ve aşırı uzun
  `Content-Length` dönüşümü adversarial inceleme sonrasında kapatıldı.

### PostgreSQL migration özeti

| Şema | Migration adı | Sağladığı sınır |
|---|---|---|
| `v0001` | `core_document_retrieval_schema` | Belge, section, sürüm, chunk, cache ve temel retrieval şeması |
| `v0002` | `durable_operator_jobs` | Privacy-safe, kalıcı operator job ledger |
| `v0003` | `retrieval_publication_integrity` | Retrieval publication bütünlüğü ve kontrollü legacy adoption |
| `v0004` | `canonical_legal_version_pilot` | Canonical instrument, hukuki sürüm, kanıt, olay, provision ve Citation modeli |
| `v0005` | `verified_corpus_release_publication` | Append-only release/activation, corpus epoch ve exact active-release görünümü |
| `v0006` | `validated_legal_status_resolver` | En dar yetkili, kanıt yetersizse abstain eden hukuki durum resolver'ı |
| `v0007` | `retained_corpus_generations` | 17 corpus ilişkisinin typed, immutable ve sealed generation kopyası |
| `v0008` | `staged_corpus_releases` | Ayrı verifier request'i, TTL/state/epoch bağı ve request-ID-only tek kullanımlık aktivasyon |
| `v0009` | `regulatory_relation_edges` | Kanıt ve inceleme kaydı taşıyan typed çapraz referans kenarları ve yalnızca doğrulanmış satırları sunan üç güvenlik-bariyerli görünüm |
| `v0010` | `corpus_release_freshness_policy` | Kapalı iki değerli freshness politika seti (`quantified_measured/unmeasured_signature_verified_pass`) ve politika-farkındalıklı staging imzası |

### Şema v8 — tamamlanan repository sınırı (tarihsel not; güncel ledger v10'da biter)

`v0008_staged_corpus_releases.py`, uygulama komutları, exact rol/ACL
sözleşmeleri, OpenShift ayrımı ve recovery envanteri commitlendi. Migration;
append-only `corpus_release_requests` ile request/activation binding tablosunu,
SECURITY DEFINER stage/activate facade'larını, immutable trigger/constraint
setini ve legacy grant temizliğini ekler. Negatif rol, çift-role, replay,
expiry, mutation, yanlış profile, eşzamanlı aktivasyon, rogue grant, katalog
tampering, gerçek LOGIN, OpenShift mount/Secret ve iki-cluster restore testleri
geçti.

Bu “repository mekanizması tamamlandı” ifadesidir; bankanın iki credential'a
aynı principal'ın erişemediğini, gerçek Secret/RBAC/rotation/audit ayrımını veya
üretim corpus'unun yayınlanabilirliğini kanıtlamaz.

### Doğrulama kanıtı

16 Temmuz 2026 tarihli güncel şema-v8 çalışma ağacında kaydedilen sonuçlar:

- PostgreSQL gerektirmeyen tam test hattı: 1.440 başarılı, 37 atlandı,
  192 seçim dışı; hata yok.
- Zorunlu PostgreSQL 17 tam test hattı: 185 başarılı, 4 ortam-kabiliyeti testi
  atlandı, 1.480 seçim dışı; hata yok.
- Migration/katalog odaklı PostgreSQL hattı: 59 başarılı.
- Uygulama/rol sözleşmesi hattı: 118 başarılı; ayrıca gerçek LOGIN/ACL hattı:
  2 başarılı.
- HTTP güvenlik hattı: ilk-byte/chunk/toplam gövde süreleri dâhil 61 başarılı.
- OpenShift manifest ve kabul hattı: dört ayrı lifecycle Job'u dâhil
  75 başarılı.
- Dokümantasyon sözleşmesi hattı: 13 başarılı.
- Ruff lint ve format kontrolleri, `uv lock --check`, `git diff --check` ve
  ayrı geçici dizine wheel/sdist build'i başarılı.
- İki ayrı disposable PostgreSQL 17.10 cluster üzerinde güncel şema-v8
  `pg_dump`/`pg_restore` tatbikatı: 53 managed object, yedi LOGIN profili, iki
  staged request/binding, iki retained generation, aynı active release ve aynı
  logical fingerprint; workflow sonucu `passed`.

Güncel kalıcı recovery kanıtı:
`docs/evidence/LOCAL_PG17_V8_RECOVERY_DRILL.md` (arşiv: `archive/pre-simplify-2026-11-09`)
ve
`docs/evidence/local-pg17-v8-restore-2026-07-16.json` (arşiv: `archive/pre-simplify-2026-11-09`).

Önceki şema-v7 kontrol noktası ayrıca korunur: PostgreSQL gerektirmeyen hatta
1.411 başarılı/34 atlandı, PostgreSQL 17 hattında 177 başarılı/4 atlandı ve
iki-cluster kurtarma tatbikatında 51 managed object ile altı LOGIN profili
doğrulandı. Tarihsel kanıt:
`docs/evidence/LOCAL_PG17_V7_RECOVERY_DRILL.md` (arşiv: `archive/pre-simplify-2026-11-09`)
ve
`docs/evidence/local-pg17-v7-restore-2026-07-16.json` (arşiv: `archive/pre-simplify-2026-11-09`).

Bu yerel sonuçlar banka üretim ortamı, gerçek corpus hukuki onayı, PITR,
hedef-hacim RPO/RTO veya OpenShift kabulü yerine geçmez.

### Bilinen sınırlar ve release engelleri

- Tracked manifest 318 belge ve 8.286 chunk bildirirken güncel pinned profile
  read-only regeneration'da 9.675 chunk üretir. Bu nedenle tracked corpus
  yeniden üretilip bağımsız incelenmeden strict publication geçmez.
- Şema v7 ile eklenen katman generation'ları saklar fakat public serving hâlâ mutable current
  tablolara bağlıdır. Generation-bound serving ve yetkili reactivation/rollback
  henüz yoktur.
- Repository'de gerçek ve yetkili bir mevzuat ailesi için tamamlanmış retained
  source/page/reviewer kanıt paketi yoktur. Mevcut canonical legal model pilot
  ve fixture kanıtıyla sınırlıdır.
- Sayfa, tablo ve formül korunumu bütün corpus için audit-grade doğrulanmış
  değildir; teknik Citation kabiliyeti kaynak otoritesini tek başına kanıtlamaz.
- Expert evaluation veri seti hâlâ draft'tır; bağımsız uzman onayı ve canlı
  model sonuçlarının release yetkilendirmesi yoktur.
- Banka IdP/CA/Route/CNI/egress, gerçek LOGIN/HBA/TLS, registry, signed image,
  backup custody, PITR, hedef veri boyutu, RPO/RTO ve OpenShift kabul kanıtı
  repository'de yoktur.
- Rate limiting ve bazı metrikler process-local'dır; multi-replica/global kota
  ve kabul edilmiş Prometheus/OpenTelemetry hattı tamamlanmamıştır.
- `MIT` lisansı ticari kullanım, değiştirme ve yeniden dağıtım izni verir.
  Dağıtılmış açık kaynak kopyalarda yetkisiz kurumsal kullanımı teknik olarak
  engellemez; farklı gelecek lisansları için hukuki değerlendirme gerekir.
- Bu sürümleme noktasında 29 aracın tamamı aynı typed result envelope'a
  geçirilmemiştir.

## 5.0.0 sonrası geliştirme dönemi — 9 Nisan–20 Haziran 2026

Bu dönem `5.0.0` paket metadata'sını koruyan çok sayıda commit içerir, ancak
ayrı patch/minor sürümleri veya Git etiketleriyle yayımlanmamıştır.

### Eklendi

- Runtime'da her açılışta BDDK scraping yapmak yerine PostgreSQL'den serving ve
  sıfır-request deployment için seed export/import akışı eklendi.
- PostgreSQL pgvector schema, seed migration ve semantic embedding backfill
  yolları eklendi; ilk kurulum/migration sırası için düzeltmeler yapıldı.
- Monolitik server; dependency injection, ayrı araç modülleri, ingest, store,
  OCR, kalite ve gözlemlenebilirlik paketlerine bölündü.
- Streamable HTTP ve stdio yaşam döngüsü, Railway shutdown tanıları, Docker,
  Compose ve Hugging Face Spaces başlangıç desteği geliştirildi.
- MCP tool-calling, NLI, BDDK terminolojisi ve canlı uçtan uca model
  değerlendirmesi için benchmark paketi eklendi. İlk veri setleri 30 tool-
  calling vakası, 30 NLI çifti ve 50 terminoloji sorusu içeriyordu.
- BDDK belge health/quality araçları, kalite tarayıcıları, bilinen hata
  etiketleri ve düzeltme/backfill komutları eklendi.
- Chandra2 OCR, CPU için zengin HTML-first extraction, PDF/DOC magic-byte ve
  HTML hata-sayfası doğrulaması, encoding corruption taraması ve formula-loss
  envanteri eklendi.
- Madde, geçici madde, ek ve alt bölüm ayrıştırma; section storage/reindex,
  exact section retrieval ve section search MCP araçları eklendi.
- Section-aware ve token-aware chunking, exact legal-reference koruma, hybrid
  arama score tanıları, gold-set vakaları ve audit-grade benchmark puanlama
  eklendi.
- Bounded document page retrieval, loose section fallback ve isteğe bağlı
  retrieval telemetry eklendi.
- MIT lisansı 21 Nisan 2026'da repository'ye eklendi.

### Değiştirildi

- Desteklenen Python tabanı `>=3.12,<3.14` olarak daraltıldı.
- Runtime canlı fetch davranışı sınırlandırılarak local corpus “airlock” yaklaşımı
  güçlendirildi.
- Corpus kapsamı geleneksel bankacılık başlıklarıyla sınırlandırıldı ve README
  Türkçe/İngilizce olarak yenilendi.
- Proje dosyaları `bddk_mcp` Python paket hiyerarşisine taşındı; kök config ve
  dokümantasyon yüzeyi sadeleştirildi.
- Hybrid arama sıralaması, exact phrase ağırlığı, semantic gap ve lexical tie-
  breaker davranışları düzenlendi.
- CI lint/container smoke testleri ve least-privilege GitHub token ayarları
  eklendi; bağımlılık güvenlik güncellemeleri uygulandı.

### Düzeltildi

- Seed import sırasında eksik `document_chunks` tablosu, migration sırası,
  singleton retry ve pgvector fallback sorunları giderildi.
- Seed UPSERT/drift detection ve eski chunk temizliği düzeltildi; import sonrası
  embedding backfill eklenerek boş semantic search engellendi.
- 51 encoding-bozuk mevzuat belgesi yeniden senkronize edildi; U+FFFD, NUL,
  HTML whitespace ve duplicate-cell extraction sorunları düzeltildi.
- Mevzuat indirmede belge türü adayları, GeneratePdf yolu, iframe/PDF/DOC
  fallback'leri ve büyük/encoded HTML hata sayfası tespiti düzeltildi.
- Bazı mevzuat ekleri ve düşmüş formüller official kaynaklardan elle
  birleştirildi/transcribe edildi; atomik patch yardımcıları eklendi.
- Search N+1 sorgusu, shutdown race, stdio background task yaşam döngüsü ve
  transport environment parsing sorunları giderildi.
- Numeric belge kimliklerinin `mevzuat_`/`bddk_` alias'larına çözülmesi ve integer
  section reference kabulü düzeltildi.
- Section indexing blind spot'ları ve section relevance görünürlüğü düzeltildi.
- Orta seviye code-review ve dependency CVE bulguları ele alındı.

## [5.0.0] — 9 Nisan 2026 — etiketlenmemiş paket sürümü

### Değiştirildi

- Paket sürümü ilk kez gerçekten `5.0.0` yapıldı.
- SQLite/ChromaDB ağırlıklı önceki tasarım PostgreSQL ve pgvector merkezli bir
  mimariye refactor edildi.
- Vector store büyük ölçüde yeniden yazıldı; full-text ve semantic sonuçları
  birleştiren retrieval yaklaşımı sadeleştirildi.
- Client, document store, sync, server, config ve exception katmanları
  sadeleştirilip test edilebilirlikleri artırıldı.
- Bağımlılık seti ve lockfile önemli ölçüde küçültüldü.
- Docker Compose ile yerel PostgreSQL geliştirme ortamı eklendi.

### Eklendi

- Arama kalitesini ölçmek için F1 evaluation testleri ve genişletilmiş test
  fixture'ları eklendi.

### Kaldırıldı

- Ayrı `sync_all.py` script'i kaldırıldı; senkronizasyon akışı uygulama
  lifecycle'ına taşındı.

## “v6” özellik dönemi — 6 Nisan 2026 — release değildir

Bu ad yalnız `95b74cc` commit mesajından gelir; o committe paket sürümü
`4.0.0` olarak kalmıştır. Repository'de `v6.0.0` etiketi yoktur.

### Eklendi

- ChromaDB tabanlı vector store ve `multilingual-e5-base` embedding modeli
  eklendi.
- 1.093 belge ve 9.377 chunk için semantic index oluşturulduğu commit
  açıklamasında kaydedildi.
- Belge getirme sırası ChromaDB → SQLite → live fetch fallback zinciri olarak
  değiştirildi.
- Railway'de SQLite sync sonrasında ChromaDB'nin otomatik oluşturulması eklendi.

### Bilinen tarihsel sınır

- Commit açıklamasındaki 1–4 ms ID retrieval ve 25–95 ms semantic search
  değerleri tarihsel geliştirici ölçümleridir; yeniden üretilebilir benchmark
  raporu veya güncel performans taahhüdü değildir.

## “v5” özellik dönemi — 6 Nisan 2026 — release değildir

Bu ad yalnız `69d0707` commit mesajından gelir; o committe paket sürümü
`4.0.0` olarak kalmıştır. Repository'de bu özelliğe karşılık gelen `v5.0.0`
etiketi yoktur.

### Eklendi

- SQLite + FTS5 tabanlı offline-first local document store eklendi.
- Mevzuat.gov.tr için HTML → PDF → iframe → legacy DOC şeklinde dört katmanlı
  indirme fallback'i eklendi.
- Store-first belge getirme ve live fetch sonucunu otomatik cache etme eklendi.
- `sync_bddk_documents`, `search_document_store` ve `document_store_stats`
  MCP araçları eklendi.
- Railway persistent volume ve ilk deployment'ta arka planda auto-sync desteği
  eklendi.

### Tarihsel veri notu

- Commit açıklaması o anda 1.093 belgenin, yaklaşık 117 MB veriyle ve sıfır
  hata ile senkronize edildiğini bildirir. Bu sayı güncel corpus kapsamı veya
  hukuki eksiksizlik garantisi değildir.

## [4.0.0] — 5 Nisan 2026 — etiketlenmemiş paket dönemi

### Eklendi

- Haftalık bülten trendlerini ve haftadan haftaya değişimleri analiz eden
  `analyze_bulletin_trends` aracı eklendi.
- Kararlar ve duyuruları bir araya getiren `get_regulatory_digest` eklendi.
- Metrikleri yan yana karşılaştıran `compare_bulletin_metrics` eklendi.
- Yeni duyuruları izleyen `check_bddk_updates` eklendi.
- 17 tabloluk aylık bankacılık istatistiklerini getiren `get_bddk_monthly`
  eklendi.

### Düzeltildi

- Aylık bültenin doğru `BasitRaporGetir` endpoint'ini kullanması sağlandı.
- Client analytics katmanı için cache erişimi açıldı.

### Test

- Commit açıklaması 56 mevcut ve 12 yeni analytics testi olmak üzere toplam
  68 testin geçtiğini bildirir.

### Yayın durumu

- `pyproject.toml` bu committe `4.0.0` oldu; `v4.0.0` Git etiketi yoktur.

## [3.0.0] — 5 Nisan 2026 — etiketlenmemiş paket dönemi

### Eklendi

- Banka, finansal kiralama, faktoring, finansman ve varlık yönetimi dâhil 340'tan
  fazla kuruluşu kapsayan `search_bddk_institutions` eklendi.
- CSRF token akışını ele alan haftalık sektör bülteni aracı
  `get_bddk_bulletin` eklendi.
- 22 bankacılık metriğinin en güncel görünümünü sunan
  `get_bddk_bulletin_snapshot` eklendi.
- Basın açıklaması ve düzenleme duyurusu arayan
  `search_bddk_announcements` eklendi.
- Bankalar için accordion, diğer kuruluşlar için tab-pane kullanan iki farklı
  HTML yapısının ayrıştırılması eklendi.

### Test

- Commit açıklaması 14 yeni data-source testiyle toplam 56 test bulunduğunu
  bildirir.

### Yayın durumu

- `pyproject.toml` bu committe `3.0.0` oldu; `v3.0.0` Git etiketi yoktur.

## [2.0.0] — 5 Nisan 2026

Git etiketi: `v2.0.0`.

### Eklendi

- BDDK mevzuat kapsamı üç sayfadan dokuz sayfaya genişletildi; commit açıklaması
  yaklaşık 1.094 belge bildirir.
- Kanun, Banka Kartları, Finansal Kiralama ve Faktoring, BDDK Düzenlemesi,
  Düzenleme Taslağı ve Mülga Düzenleme kategorileri eklendi.
- Mevzuat.gov.tr için kanun, tüzük, kararname ve diğer belge türleri
  genişletildi.
- `date_from`/`date_to` tarih aralığı filtresi eklendi.
- Başlık > stem > substring ağırlıklı relevance sıralaması eklendi.
- Yaklaşık 50 ek kalıbı kullanan temel Türkçe morphology/stemming desteği
  eklendi.
- Restart sonrasında yaşayan disk cache (`.cache.json`) ve
  `bddk_cache_status` tanı aracı eklendi.

### Değiştirildi

- HTTP çağrılarına üç denemeli exponential backoff eklendi.
- Belge fetch/PDF conversion hataları ve sayfa hataları daha açıklayıcı ve
  kontrollü hâle getirildi.

### Test

- Pytest/pytest-asyncio kurulumu ve helper/search mantığını kapsayan 42 unit test
  eklendi.

## [1.0.0] — 5 Nisan 2026

Git etiketi: `v1.0.0`.
Etiket altındaki paket metadata'sı tarihsel olarak `0.1.0` değerini taşır.

### Eklendi

- BDDK Kurul Kararları ile yönetmelik, genelge, tebliğ ve rehberleri arayıp
  getiren ilk MCP server eklendi.
- Bilgi Sistemleri, Sermaye Yeterliliği ve Tekdüzen Hesap Planı başlıkları için
  kategori filtresi ve Türkçe-aware anahtar kelime araması eklendi.
- BDDK ve mevzuat.gov.tr kaynaklarından PDF belge getirme eklendi.
- Bir saat TTL'li in-memory cache eklendi.

## Git kanıtları ve karşılaştırma bağlantıları

- [`v1.0.0` etiketi](https://github.com/omercagatay/bddk-mcp/tree/v1.0.0)
  — commit `526abee`.
- [`v2.0.0` etiketi](https://github.com/omercagatay/bddk-mcp/tree/v2.0.0)
  — commit `c64eed4`.
- [`3.0.0` paket dönemi](https://github.com/omercagatay/bddk-mcp/commit/717b1da099dbd1f507878e8fa825a51a27b29a3d)
  — etiketlenmemiş commit `717b1da`.
- [`4.0.0` paket dönemi](https://github.com/omercagatay/bddk-mcp/commit/347715e31583df3be58ae4dba69bfd7bcef66a6c)
  — etiketlenmemiş commit `347715e`.
- [“v5” SQLite özellik commit'i](https://github.com/omercagatay/bddk-mcp/commit/69d0707e98c1b478b51fdc71be1446753452170d)
  — paket sürümü bu noktada `4.0.0`.
- [“v6” ChromaDB özellik commit'i](https://github.com/omercagatay/bddk-mcp/commit/95b74cc22bd28cc5c9894f5412858effd19d1f3e)
  — paket sürümü bu noktada `4.0.0`.
- [Gerçek `5.0.0` paket refactor'u](https://github.com/omercagatay/bddk-mcp/commit/1364318abbeeaeb9da1eb639c4a8cfb7e1d3aa33)
  — etiketlenmemiş commit `1364318`.
- [`5.0.1` dalının başlangıç commit'i](https://github.com/omercagatay/bddk-mcp/commit/316325f4b68e0602a9585ee7b8c503434e0545ff)
  — MCP runtime/bootstrap stabilizasyonu.
- [`5.0.1` şema-v7 doğrulama noktası](https://github.com/omercagatay/bddk-mcp/commit/461d4e48f4baf3afe534e2a80200d33ce13ff811)
  — iki-cluster recovery kanıtı.
- `5.0.1` şema-v8 kod doğrulama noktası — bu çalışma dalındaki commit
  `7cd6242`; staged verifier/publisher sınırı ve adversarial düzeltmeler.
- `5.0.1` şema-v8 operasyon/recovery belge noktası — bu çalışma dalındaki
  commit `83d31a4`; güncel iki-cluster kanıtı ve işletim belgeleri.

[Yayınlanmadı]: https://github.com/omercagatay/bddk-mcp/compare/v2.0.0...HEAD
[5.0.0]: https://github.com/omercagatay/bddk-mcp/commit/1364318abbeeaeb9da1eb639c4a8cfb7e1d3aa33
[4.0.0]: https://github.com/omercagatay/bddk-mcp/commit/347715e31583df3be58ae4dba69bfd7bcef66a6c
[3.0.0]: https://github.com/omercagatay/bddk-mcp/commit/717b1da099dbd1f507878e8fa825a51a27b29a3d
[2.0.0]: https://github.com/omercagatay/bddk-mcp/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/omercagatay/bddk-mcp/tree/v1.0.0
