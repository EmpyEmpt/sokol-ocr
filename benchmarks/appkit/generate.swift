// Render fictional Mac UI crops without a display, app, accessibility tree or OCR.
// swift generate.swift [output-directory]
import AppKit
import CoreText
import CryptoKit
import ImageIO

let out = URL(fileURLWithPath: CommandLine.arguments.dropFirst().first ?? "generated", isDirectory: true)
try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
var labels = Data(), screens = Data()

func json(_ fields: [String: Any]) -> Data {
    try! JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys, .withoutEscapingSlashes]) + Data([10])
}
func save(_ name: String, _ bytes: Data) throws {
    try bytes.write(to: out.appendingPathComponent(name))
}

// Coordinates for layout are points from the top left. The manifest uses physical pixels.
final class Canvas {
    let name: String, group: String, layout: String
    let scale: Int, dark: Bool, width: Int, height: Int
    let ctx: CGContext
    let bg: Int, panel: Int, ink: Int, muted: Int, rule: Int, selection: Int, accent: Int
    init(_ group: String, _ n: Int, _ layout: String, _ w: Int, _ h: Int) {
        self.group = group
        self.layout = layout
        name = String(format: "%@-%02d.png", group, n + 1)
        scale = 1 + ((n / 4 + n % 2) % 2)
        dark = (n / 4 + n / 8 + n % 4 + n / 2) % 2 == 1
        width = w * scale
        height = h * scale
        ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                        bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)!
        bg = dark ? 0x222326 : 0xffffff
        panel = dark ? 0x2d2e31 : 0xf2f3f5
        ink = dark ? 0xf9f9fb : 0x191a1c
        muted = dark ? 0xb9bac1 : 0x5c606a
        rule = dark ? 0x45464c : 0xdcdde1
        selection = dark ? 0x243f60 : 0xe0edff
        accent = dark ? 0x4095ff : 0x0067dc
        ctx.setShouldSmoothFonts(false)
        box(0, 0, w, h, bg)
    }
    func color(_ rgb: Int) -> CGColor {
        CGColor(srgbRed: CGFloat(rgb >> 16) / 255, green: CGFloat(rgb >> 8 & 255) / 255,
                blue: CGFloat(rgb & 255) / 255, alpha: 1)
    }
    func box(_ x: Int, _ y: Int, _ w: Int, _ h: Int, _ c: Int, _ r: Int = 0) {
        let rect = CGRect(x: x * scale, y: height - (y + h) * scale, width: w * scale, height: h * scale)
        let radius = CGFloat(r * scale)
        ctx.setFillColor(color(c))
        ctx.addPath(CGPath(roundedRect: rect, cornerWidth: radius, cornerHeight: radius, transform: nil))
        ctx.fillPath()
    }
    func header(_ w: Int) {
        box(0, 0, w, 46, panel)
        box(0, 45, w, 1, rule)
        for (i,c) in [0xff6058, 0xffbd30, 0x27c840].enumerated() { box(17 + 20*i, 17, 12, 12, c, 6) }
    }
    func toggle(_ x: Int, _ y: Int, _ on: Bool) {
        box(x, y-9, 31, 18, on ? accent : 0x95969c, 9)
        box(x+(on ? 14 : 2), y-7, 14, 14, 0xffffff, 7)
    }
    func mark(_ x: Int, _ y: Int, _ i: Int) {
        let c = [0x047ddb, 0x20996a, 0x9352c7, 0xcb6633][i % 4]
        box(x, y-10, 20, 20, c, 5)
        for j in 0..<3 { box(x+4, y-5+j*4, j == 2 ? 8 : 12, 2, 0xffffff, 1) }
    }

    // Render upright into an isolated transparent bitmap, then measure the actual
    // antialiased glyph coverage, including marks outside typographic line bounds.
    func label(_ text: String, _ lang: String, _ x: Int, _ y: Int, _ maxWidth: Int,
               _ pt: Int = 14, _ style: NSFont.Weight = .regular, _ c: Int? = nil,
               centered: Bool = false, mono: Bool = false) {
        let size = pt * scale
        let font = mono ? NSFont.monospacedSystemFont(ofSize: CGFloat(size), weight: style)
                        : NSFont.systemFont(ofSize: CGFloat(size), weight: style)
        let string = NSAttributedString(string: text, attributes: [
            .font: font, NSAttributedString.Key(kCTForegroundColorAttributeName as String): color(c ?? ink),
            NSAttributedString.Key(kCTLanguageAttributeName as String): lang
        ])
        let line = CTLineCreateWithAttributedString(string)
        let w = Int(ceil(CTLineGetTypographicBounds(line, nil, nil, nil))) + size*2, h = size*4
        let layer = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8,
                              bytesPerRow: w*4, space: ctx.colorSpace!, bitmapInfo: ctx.bitmapInfo.rawValue)!
        layer.setShouldSmoothFonts(false)
        layer.textPosition = CGPoint(x: size, y: size*2)
        CTLineDraw(line, layer)
        let bytes = layer.data!.assumingMemoryBound(to: UInt8.self)
        var left = w, right = -1, top = h, bottom = -1
        for row in 0..<h {
            for col in 0..<w where bytes[(row*w+col)*4+3] != 0 {
                left = min(left, col)
                right = max(right, col)
                top = min(top, row)
                bottom = max(bottom, row)
            }
        }
        let bw = right-left+1, bh = bottom-top+1
        let shift = centered ? (maxWidth*scale-bw)/2 : (["ar","he"].contains(lang) ? maxWidth*scale-bw : 0)
        let px = x*scale + shift, py = y*scale - bh/2
        precondition(left>0 && right<w-1 && top>0 && bottom<h-1 && bw>0 && bw<=maxWidth*scale
            && px>=0 && px+bw<=width && py>=0 && py+bh<=height,
            "\(name) invalid text placement: \(text), needs \(bw) px in \(maxWidth*scale)")
        ctx.draw(layer.makeImage()!, in: CGRect(x: px-left, y: height-py+top-h, width: w, height: h))
        labels += json(["file":name,"lang":lang,"text":text,"x":px,"y":py,"w":bw,"h":bh])
    }

    func finish() throws {
        let bytes = Data(bytesNoCopy: ctx.data!, count: width*height*4, deallocator: .none)
        let hash = SHA256.hash(data: bytes).map { String(format:"%02x",$0) }.joined()
        screens += json(["file":name,"group":group,"layout":layout,"scale":scale,"width":width,
                         "height":height,"theme":dark ? "dark" : "light","rgba_sha256":hash])
        let dst = CGImageDestinationCreateWithURL(out.appendingPathComponent(name) as CFURL,
                                                  "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(dst, ctx.makeImage()!, nil)
        guard CGImageDestinationFinalize(dst) else { throw CocoaError(.fileWriteUnknown) }
    }
}

func words(_ s: String) -> [String] { s.components(separatedBy: "|") }

// Six workspaces, each with a settings page, file browser, run log and command search.
// Mixed pages keep one language per element, as in a localized shell with imported content.
let sections = [
    "Appearance|Follow system theme|Reduce motion|Use larger icons|Hide the status bar|Highlight active panels|Group similar windows",
    "Notifications|Play a sound|Summarize quiet hours|Show message previews|Mute archived threads|Repeat missed alerts|Include calendar changes",
    "Storage|Keep an offline copy|Compress older files|Show disk usage|Remove empty folders|Check files on import|Back up on exit",
    "Editing|Correct spelling|Replace double spaces|Show line numbers|Match indentation|Wrap long paragraphs|Underline links",
    "Privacy|Lock when idle|Hide recent projects|Clear search history on exit|Blur hidden windows|Block remote images|Remove location data",
    "Sharing|Ask before sending|Use temporary links|Allow comments|Show contributor names|Notify me of edits|Include project notes",
    "Оформление|Как в системе|Уменьшить движение|Увеличить значки|Скрыть строку состояния|Выделять активные панели|Группировать похожие окна",
    "Уведомления|Включить звук|Показывать сводку утром|Показывать текст сообщений|Отключить звук в архиве|Повторять пропущенные сигналы|Учитывать изменения в календаре",
    "Хранилище|Хранить копию на диске|Сжимать старые файлы|Показывать занятое место|Удалять пустые папки|Проверять файлы при импорте|Создавать копию при выходе",
    "Редактор|Исправлять опечатки|Убирать двойные пробелы|Показывать номера строк|Сохранять отступы|Переносить длинные строки|Подчёркивать ссылки",
    "Приватность|Блокировать при простое|Скрывать недавние проекты|Очищать историю при выходе|Размывать скрытые окна|Блокировать внешние картинки|Удалять геоданные",
    "Общий доступ|Спрашивать перед отправкой|Создавать временные ссылки|Разрешить комментарии|Показывать имена участников|Сообщать о правках|Прикреплять заметки проекта"
].map(words)
let files = [
    "Coast survey|Dune samples|Harbour plan|Tide marks|Water levels|Red beacon|North pier|Landing sites|Coral beds",
    "Rehearsal|Stage lights|Second act|Opening scene|Cue sheet|Piano score|Guest seats|Set sketches|Sound check",
    "Field kitchen|Shopping list|Soup recipes|Bread dough|Fresh herbs|Meal plan|Packing notes|Water supply|Tea blends",
    "City archives|Stone bridge|Museum map|Tram lines|Clock tower|Old market|Street names|River walk|West gate",
    "Observatory|Star tracker|Moon phases|Weather log|Lens review|Night shift|Cloud cover|Exposures|Dawn report",
    "Print workshop|Cover proofs|Ink levels|Letter forms|Page order|Index cards|Binding notes|Short run|Paper sizes",
    "Экспедиция|Образцы песка|План гавани|Следы прилива|Уровень воды|Красный маяк|Северный пирс|Места высадки|Коралловые рифы",
    "Репетиция|Свет на сцене|Вторая часть|Первая сцена|Список реплик|Партитура|Гостевые места|Эскизы декораций|Проверка звука",
    "Полевая кухня|Список покупок|Рецепты супов|Хлебное тесто|Свежая зелень|План питания|Сбор вещей|Запасы воды|Чайные смеси",
    "Городской архив|Каменный мост|Карта музеев|Трамвайные пути|Часовая башня|Старый рынок|Названия улиц|Набережная|Западные ворота",
    "Обсерватория|Звёздный датчик|Фазы Луны|Журнал погоды|Обзор оптики|Ночная смена|Облачность|Выдержки|Утренний отчёт",
    "Типография|Пробные обложки|Запас чернил|Начертания|Порядок страниц|Карточки|Переплёт|Малый тираж|Форматы бумаги"
].map(words)
func workspace(_ group: String, _ n: Int) throws {
    let k = n / 4, mode = n % 4, pt = 13 + k % 3
    let chrome = group == "ru" || (group == "mixed" && k % 2 == 0) ? "ru" : "en"
    let content = group == "mixed" ? (chrome == "en" ? "ru" : "en") : chrome
    let nav = chrome == "ru" ? 6 : 0, body = content == "ru" ? 6 : 0
    func ui(_ en: String, _ ru: String) -> String { nav == 0 ? en : ru }
    func item(_ en: String, _ ru: String) -> String { body == 0 ? en : ru }
    let names = files[body+k], w = [706, 760, 824, 586][mode], h = [406, 426, 436, 398][mode]
    let a = Canvas(group, n, ["settings","table","activity","palette"][mode], w, h)
    a.header(w)
    func title(_ text: String, _ lang: String) {
        a.label(text,lang,100,23,w-200,14,.semibold,centered:true)
    }
    func button(_ text: String, _ wide: Int = 124) {
        a.box(w-wide-16,h-39,wide,28,0x0067dc,7)
        a.label(text,chrome,w-wide-12,h-25,wide-8,13,.medium,0xffffff,centered:true)
    }
    switch mode {
    case 0:
        title(ui("Settings","Настройки"),chrome)
        a.box(0,46,194,h-46,a.panel)
        a.box(193,46,1,h-46,a.rule)
        for i in 0..<6 {
            let y = 81 + i*39
            if i == k { a.box(9,y-16,175,32,a.selection,7) }
            a.mark(18,y,i)
            a.label(sections[nav+i][0],chrome,48,y,132,13,i == k ? .semibold : .regular)
        }
        let section = sections[body+k]
        a.label(section[0],content,219,80,440,20,.bold)
        a.box(218,108,464,240,a.panel,10)
        for i in 0..<6 {
            let y = 128 + i*40
            if i>0 { a.box(233,y-20,434,1,a.rule) }
            a.label(section[i+1],content,233,y,370,pt)
            a.toggle(635,y,(i+k*2)%5<3)
        }
        button(ui("Reset settings","Сбросить настройки"),164)
    case 1:
        title(names[0],content)
        let columns = words(ui("Document|Edited|File size|Access","Документ|Изменён|Размер|Доступ"))
        let xs = [49,315,495,620], widths = [246,166,108,130]
        for j in 0..<4 { a.label(columns[j],chrome,xs[j],67,widths[j],12,.semibold,a.muted) }
        a.box(0,85,w,1,a.rule)
        for i in 0..<8 {
            let y = 104+i*35, day = 28-i-k, size = 20+((i*71+k*32)%453)
            if i == (k+2)%8 { a.box(9,y-17,w-18,34,a.selection,6) }
            else if i%2==1 { a.box(9,y-17,w-18,34,a.panel,6) }
            a.mark(17,y,i+k)
            a.label(names[i+1],content,xs[0],y,widths[0],pt,.medium)
            a.label(ui("May \(day), 2026","\(day) мая 2026 г."),chrome,xs[1],y,widths[1],13)
            a.label(ui("\(size) KB","\(size) КБ"),chrome,xs[2],y,widths[2],13)
            let access = words(ui("Private|Shared|Read only","Личный|Общий|Чтение"))[(i+k)%3]
            a.label(access,chrome,xs[3],y,widths[3],13,.regular,a.muted)
        }
        a.box(0,375,w,1,a.rule)
        a.label(ui("1 of 8 selected","Выбрано 1 из 8"),chrome,18,h-25,270,13,.regular,a.muted)
        button(ui("Open file","Открыть файл"))
    case 2:
        title(ui("Transfer log","Журнал передачи"),chrome)
        a.label(names[0],content,23,78,495,21,.bold)
        let count = 8*37+k*13
        a.label(ui("\(count) files copied","Скопировано файлов: \(count)"),chrome,524,78,272,14,.medium)
        a.box(23,105,w-46,5,a.rule,2)
        a.box(23,105,458+k*51,5,a.accent,2)
        a.box(0,133,w,246,a.panel)
        for i in 0..<8 {
            let y = 155+i*29, sec = 3+i*5+k
            let status = words(item("Copied|Skipped|Verified|Updated","Копия|Пропуск|Проверка|Обновлено"))[(i+k)%4]
            let time = String(format:"%02d:%02d:%02d",10+k,25+k,sec)
            let line = "\(time) \(status) ./\(names[0])/\(names[i+1]).\(["csv","md","pdf","txt"][i%4])"
            a.label(line,content,23,y,w-46,pt-1,.regular,(i+k)%4 == 1 ? a.muted : a.ink,mono:true)
        }
        a.label(ui("Next sync at \(11+k):30","Следующий сеанс в \(11+k):30"),chrome,23,h-25,410,13,.regular,a.muted)
        button(ui("Pause","Приостановить"),142)
    default:
        title(ui("Quick actions","Быстрые действия"),chrome)
        a.box(16,58,w-32,40,a.accent,10)
        a.box(18,60,w-36,36,a.bg,8)
        let verbs = words(item("Open|Export|Archive|Share|Compare|Restore","Открыть|Экспортировать|В архив|Поделиться|Сравнить|Восстановить"))
        a.label(verbs[k],content,31,78,w-70,18,.medium)
        a.label(ui("In this workspace","В этом проекте"),chrome,24,122,360,12,.semibold,a.muted)
        for i in 0..<5 {
            let y = 151+i*40
            let selected = i == (k+1)%5
            if selected { a.box(12,y-18,w-24,36,0x0067dc,8) }
            a.mark(24,y,i+k)
            let quoted = item("“\(names[i+1])”","«\(names[i+1])»")
            a.label("\(verbs[k]) \(quoted)",content,58,y,380,pt,.medium,selected ? 0xffffff : a.ink)
            a.label(ui("File \(i+1)","Файл \(i+1)"),chrome,477,y,88,12,.regular,selected ? 0xffffff : a.muted)
        }
        a.box(0,347,w,1,a.rule)
        a.label(ui("5 matching actions","Найдено действий: 5"),chrome,20,h-25,340,13,.regular,a.muted)
        button(ui("Run action","Выполнить"))
    }
    try a.finish()
}

// Each column is a different localized action. Language order rotates between screens.
let messages = """
en|Open a folder|Save a copy|Create a project|Close this window|Show recent files|Restore the original|Move to trash|Copy the link|Search by name|Edit the title|Send a message|Download all files|Invite a member|Review changes|Choose a language|Reset settings|Start recording|Pause playback|Turn off the sound|Print this page|Add a note|Sort by date|Export a report|Check for updates
es|Abrir una carpeta|Guardar una copia|Crear un proyecto|Cerrar esta ventana|Mostrar archivos recientes|Restaurar el original|Mover a la papelera|Copiar el enlace|Buscar por nombre|Editar el título|Enviar un mensaje|Descargar todos los archivos|Invitar a un miembro|Revisar cambios|Elegir un idioma|Restablecer ajustes|Iniciar grabación|Pausar reproducción|Desactivar el sonido|Imprimir esta página|Añadir una nota|Ordenar por fecha|Exportar un informe|Buscar actualizaciones
fr|Ouvrir un dossier|Enregistrer une copie|Créer un projet|Fermer cette fenêtre|Afficher les fichiers récents|Restaurer l’original|Mettre à la corbeille|Copier le lien|Rechercher par nom|Modifier le titre|Envoyer un message|Tout télécharger|Inviter un membre|Vérifier les modifications|Choisir une langue|Réinitialiser les réglages|Démarrer l’enregistrement|Mettre en pause|Couper le son|Imprimer cette page|Ajouter une note|Trier par date|Exporter un rapport|Rechercher des mises à jour
de|Ordner öffnen|Kopie speichern|Projekt erstellen|Dieses Fenster schließen|Letzte Dateien anzeigen|Original wiederherstellen|In den Papierkorb legen|Link kopieren|Nach Namen suchen|Titel bearbeiten|Nachricht senden|Alle Dateien herunterladen|Mitglied einladen|Änderungen prüfen|Sprache auswählen|Einstellungen zurücksetzen|Aufnahme starten|Wiedergabe anhalten|Ton ausschalten|Diese Seite drucken|Notiz hinzufügen|Nach Datum sortieren|Bericht exportieren|Nach Updates suchen
pt|Abrir uma pasta|Salvar uma cópia|Criar um projeto|Fechar esta janela|Mostrar arquivos recentes|Restaurar o original|Mover para a lixeira|Copiar o link|Buscar por nome|Editar o título|Enviar uma mensagem|Baixar todos os arquivos|Convidar um membro|Revisar alterações|Escolher um idioma|Redefinir ajustes|Iniciar gravação|Pausar reprodução|Desativar o som|Imprimir esta página|Adicionar uma nota|Ordenar por data|Exportar um relatório|Verificar atualizações
it|Apri una cartella|Salva una copia|Crea un progetto|Chiudi questa finestra|Mostra file recenti|Ripristina l’originale|Sposta nel cestino|Copia il collegamento|Cerca per nome|Modifica il titolo|Invia un messaggio|Scarica tutti i file|Invita un membro|Controlla le modifiche|Scegli una lingua|Ripristina le impostazioni|Avvia la registrazione|Sospendi la riproduzione|Disattiva l’audio|Stampa questa pagina|Aggiungi una nota|Ordina per data|Esporta un rapporto|Verifica aggiornamenti
nl|Map openen|Kopie bewaren|Project maken|Dit venster sluiten|Recente bestanden tonen|Origineel herstellen|Naar prullenmand verplaatsen|Koppeling kopiëren|Zoeken op naam|Titel bewerken|Bericht verzenden|Alle bestanden downloaden|Lid uitnodigen|Wijzigingen controleren|Taal kiezen|Instellingen herstellen|Opname starten|Afspelen pauzeren|Geluid uitschakelen|Deze pagina afdrukken|Notitie toevoegen|Sorteren op datum|Rapport exporteren|Zoeken naar updates
tr|Klasör aç|Kopyasını kaydet|Proje oluştur|Bu pencereyi kapat|Son dosyaları göster|Özgün hâline döndür|Çöp kutusuna taşı|Bağlantıyı kopyala|Ada göre ara|Başlığı düzenle|Mesaj gönder|Tüm dosyaları indir|Üye davet et|Değişiklikleri incele|Dil seç|Ayarları sıfırla|Kaydı başlat|Oynatmayı duraklat|Sesi kapat|Bu sayfayı yazdır|Not ekle|Tarihe göre sırala|Raporu dışa aktar|Güncellemeleri denetle
pl|Otwórz folder|Zapisz kopię|Utwórz projekt|Zamknij to okno|Pokaż ostatnie pliki|Przywróć oryginał|Przenieś do kosza|Kopiuj łącze|Szukaj według nazwy|Edytuj tytuł|Wyślij wiadomość|Pobierz wszystkie pliki|Zaproś członka|Sprawdź zmiany|Wybierz język|Resetuj ustawienia|Rozpocznij nagrywanie|Wstrzymaj odtwarzanie|Wyłącz dźwięk|Wydrukuj tę stronę|Dodaj notatkę|Sortuj według daty|Eksportuj raport|Sprawdź aktualizacje
vi|Mở thư mục|Lưu bản sao|Tạo dự án|Đóng cửa sổ này|Hiện tệp gần đây|Khôi phục bản gốc|Chuyển vào thùng rác|Sao chép liên kết|Tìm theo tên|Sửa tiêu đề|Gửi tin nhắn|Tải tất cả tệp xuống|Mời thành viên|Xem lại thay đổi|Chọn ngôn ngữ|Đặt lại cài đặt|Bắt đầu ghi âm|Tạm dừng phát|Tắt âm thanh|In trang này|Thêm ghi chú|Sắp xếp theo ngày|Xuất báo cáo|Kiểm tra bản cập nhật
id|Buka folder|Simpan salinan|Buat proyek|Tutup jendela ini|Tampilkan berkas terbaru|Pulihkan versi asli|Pindahkan ke sampah|Salin tautan|Cari berdasarkan nama|Edit judul|Kirim pesan|Unduh semua berkas|Undang anggota|Tinjau perubahan|Pilih bahasa|Atur ulang pengaturan|Mulai merekam|Jeda pemutaran|Matikan suara|Cetak halaman ini|Tambahkan catatan|Urutkan berdasarkan tanggal|Ekspor laporan|Periksa pembaruan
cs|Otevřít složku|Uložit kopii|Vytvořit projekt|Zavřít toto okno|Zobrazit nedávné soubory|Obnovit originál|Přesunout do koše|Kopírovat odkaz|Hledat podle názvu|Upravit název|Odeslat zprávu|Stáhnout všechny soubory|Pozvat člena|Zkontrolovat změny|Vybrat jazyk|Obnovit nastavení|Spustit nahrávání|Pozastavit přehrávání|Vypnout zvuk|Vytisknout tuto stránku|Přidat poznámku|Seřadit podle data|Exportovat zprávu|Vyhledat aktualizace
sv|Öppna en mapp|Spara en kopia|Skapa ett projekt|Stäng det här fönstret|Visa senaste filer|Återställ originalet|Flytta till papperskorgen|Kopiera länken|Sök efter namn|Redigera titeln|Skicka ett meddelande|Hämta alla filer|Bjud in en medlem|Granska ändringar|Välj språk|Återställ inställningar|Starta inspelning|Pausa uppspelning|Stäng av ljudet|Skriv ut den här sidan|Lägg till en anteckning|Sortera efter datum|Exportera en rapport|Sök efter uppdateringar
ro|Deschide un dosar|Salvează o copie|Creează un proiect|Închide această fereastră|Arată fișierele recente|Restaurează originalul|Mută la coș|Copiază linkul|Caută după nume|Editează titlul|Trimite un mesaj|Descarcă toate fișierele|Invită un membru|Verifică modificările|Alege o limbă|Resetează setările|Începe înregistrarea|Întrerupe redarea|Oprește sunetul|Tipărește această pagină|Adaugă o notă|Sortează după dată|Exportă un raport|Caută actualizări
ru|Открыть папку|Сохранить копию|Создать проект|Закрыть это окно|Показать недавние файлы|Восстановить оригинал|Переместить в корзину|Скопировать ссылку|Найти по имени|Изменить заголовок|Отправить сообщение|Скачать все файлы|Пригласить участника|Проверить изменения|Выбрать язык|Сбросить настройки|Начать запись|Приостановить воспроизведение|Выключить звук|Напечатать эту страницу|Добавить заметку|Сортировать по дате|Экспортировать отчёт|Проверить обновления
uk|Відкрити папку|Зберегти копію|Створити проєкт|Закрити це вікно|Показати недавні файли|Відновити оригінал|Перемістити до кошика|Скопіювати посилання|Знайти за назвою|Змінити заголовок|Надіслати повідомлення|Завантажити всі файли|Запросити учасника|Перевірити зміни|Вибрати мову|Скинути налаштування|Почати запис|Призупинити відтворення|Вимкнути звук|Надрукувати цю сторінку|Додати нотатку|Сортувати за датою|Експортувати звіт|Перевірити оновлення
zh|打开文件夹|保存副本|创建项目|关闭此窗口|显示最近的文件|恢复原件|移到废纸篓|复制链接|按名称搜索|编辑标题|发送消息|下载所有文件|邀请成员|查看更改|选择语言|重置设置|开始录制|暂停播放|关闭声音|打印此页|添加备注|按日期排序|导出报告|检查更新
ja|フォルダを開く|コピーを保存|プロジェクトを作成|このウインドウを閉じる|最近のファイルを表示|元に戻す|ゴミ箱に移動|リンクをコピー|名前で検索|タイトルを編集|メッセージを送信|すべてのファイルをダウンロード|メンバーを招待|変更を確認|言語を選択|設定をリセット|録音を開始|再生を一時停止|音を消す|このページを印刷|メモを追加|日付順に並べ替え|レポートを書き出す|アップデートを確認
ko|폴더 열기|복사본 저장|프로젝트 만들기|이 창 닫기|최근 파일 표시|원본 복원|휴지통으로 이동|링크 복사|이름으로 검색|제목 편집|메시지 보내기|모든 파일 다운로드|멤버 초대|변경 사항 검토|언어 선택|설정 초기화|녹음 시작|재생 일시 정지|소리 끄기|이 페이지 인쇄|메모 추가|날짜순 정렬|보고서 내보내기|업데이트 확인
ar|فتح مجلد|حفظ نسخة|إنشاء مشروع|إغلاق هذه النافذة|عرض الملفات الأخيرة|استعادة النسخة الأصلية|نقل إلى سلة المهملات|نسخ الرابط|البحث بالاسم|تعديل العنوان|إرسال رسالة|تنزيل جميع الملفات|دعوة عضو|مراجعة التغييرات|اختيار اللغة|إعادة ضبط الإعدادات|بدء التسجيل|إيقاف التشغيل مؤقتًا|كتم الصوت|طباعة هذه الصفحة|إضافة ملاحظة|الفرز حسب التاريخ|تصدير تقرير|البحث عن تحديثات
hi|फ़ोल्डर खोलें|एक कॉपी सहेजें|प्रोजेक्ट बनाएँ|यह विंडो बंद करें|हाल की फ़ाइलें दिखाएँ|मूल प्रति बहाल करें|ट्रैश में भेजें|लिंक कॉपी करें|नाम से खोजें|शीर्षक बदलें|संदेश भेजें|सभी फ़ाइलें डाउनलोड करें|सदस्य को आमंत्रित करें|बदलावों की समीक्षा करें|भाषा चुनें|सेटिंग रीसेट करें|रिकॉर्डिंग शुरू करें|प्लेबैक रोकें|आवाज़ बंद करें|यह पेज प्रिंट करें|नोट जोड़ें|तारीख के अनुसार क्रम लगाएँ|रिपोर्ट एक्सपोर्ट करें|अपडेट देखें
bn|ফোল্ডার খুলুন|একটি কপি সংরক্ষণ করুন|প্রকল্প তৈরি করুন|এই উইন্ডো বন্ধ করুন|সাম্প্রতিক ফাইল দেখান|মূল কপি ফিরিয়ে আনুন|ট্র্যাশে সরান|লিংক কপি করুন|নাম দিয়ে খুঁজুন|শিরোনাম বদলান|বার্তা পাঠান|সব ফাইল ডাউনলোড করুন|সদস্যকে আমন্ত্রণ জানান|পরিবর্তন পর্যালোচনা করুন|ভাষা বেছে নিন|সেটিংস রিসেট করুন|রেকর্ডিং শুরু করুন|সাময়িকভাবে থামান|শব্দ বন্ধ করুন|এই পৃষ্ঠা প্রিন্ট করুন|নোট যোগ করুন|তারিখ অনুযায়ী সাজান|প্রতিবেদন রপ্তানি করুন|আপডেট খুঁজুন
th|เปิดโฟลเดอร์|บันทึกสำเนา|สร้างโครงการ|ปิดหน้าต่างนี้|แสดงไฟล์ล่าสุด|กู้คืนต้นฉบับ|ย้ายไปที่ถังขยะ|คัดลอกลิงก์|ค้นหาตามชื่อ|แก้ไขชื่อเรื่อง|ส่งข้อความ|ดาวน์โหลดไฟล์ทั้งหมด|เชิญสมาชิก|ตรวจสอบการเปลี่ยนแปลง|เลือกภาษา|รีเซ็ตการตั้งค่า|เริ่มบันทึก|หยุดเล่นชั่วคราว|ปิดเสียง|พิมพ์หน้านี้|เพิ่มบันทึก|เรียงตามวันที่|ส่งออกรายงาน|ตรวจหาการอัปเดต
he|פתיחת תיקייה|שמירת עותק|יצירת פרויקט|סגירת החלון הזה|הצגת קבצים אחרונים|שחזור המקור|העברה לפח|העתקת הקישור|חיפוש לפי שם|עריכת הכותרת|שליחת הודעה|הורדת כל הקבצים|הזמנת חבר|סקירת שינויים|בחירת שפה|איפוס ההגדרות|התחלת הקלטה|השהיית הנגינה|השתקת הקול|הדפסת דף זה|הוספת הערה|מיון לפי תאריך|ייצוא דוח|בדיקת עדכונים
""".components(separatedBy:"\n").map(words)

func translations(_ n: Int) throws {
    let mode = n % 4, columns = mode == 3 ? 3 : 2, rows = 24/columns
    let pt = 13 + (n/4)%4, step = [37,32,34,51][mode], cell = [358,318,344,313][mode]
    let w = 36 + cell*columns, h = 156 + step*rows
    let a = Canvas("all24", n, ["settings","table","activity","palette"][mode], w, h)
    a.header(w)
    let title = ["Language availability","Translation review","Import preview","Command previews"][mode]
    a.label(title,"en",100,23,w-200,14,.semibold,centered:true)
    let heading = ["Enabled translations","Localized labels","Incoming changes","Menu commands"][mode]
    a.label(heading,"en",25,75,w-225,19,.bold)
    a.label("String \(n+1) of 24","en",w-151,75,136,13,.medium,a.muted,centered:true)
    for i in 0..<24 {
        let row = i / columns, x = 18 + (i % columns)*cell, y = 100 + row*step + step/2
        let phrase = messages[(i+n*5)%24]
        switch mode {
        case 0:
            a.box(x+3,y-step/2,cell-6,step-1,a.panel)
            a.label(phrase[n+1],phrase[0],x+14,y,cell-74,pt)
            a.toggle(x+cell-47,y,(n+i)%7 != 0)
        case 1:
            if row%2 == 0 { a.box(x,y-step/2,cell,step,a.panel) }
            a.label(phrase[n+1],phrase[0],x+13,y,cell-26,pt)
        case 2:
            a.box(x+11,y-4,8,8,(i+n)%6 == 1 ? 0xe7a229 : 0x37ad68,4)
            a.label(phrase[n+1],phrase[0],x+31,y,cell-46,pt,.regular,i%3 == 2 ? a.muted : a.ink)
            a.box(x+10,y+step/2-1,cell-20,1,a.rule)
        default:
            let selected = i == (n*7)%24
            a.box(x+4,y-21,cell-8,42,selected ? 0x0067dc : a.panel,8)
            a.label(phrase[n+1],phrase[0],x+12,y,cell-24,pt,.medium,selected ? 0xffffff : a.ink,centered:true)
        }
    }
    let footer = ["Check availability","24 languages","20 ready, 4 pending","Select a command"][mode]
    a.label(footer,"en",25,h-27,285,13,.regular,a.muted)
    a.box(w-152,h-42,130,30,0x0067dc,7)
    a.label(["Save changes","Approve all","Import ready","Edit label"][mode],"en",w-148,h-27,122,13,.medium,0xffffff,centered:true)
    try a.finish()
}

for group in ["en","ru","mixed","all24"] {
    for n in 0..<24 {
        try autoreleasepool {
            if group == "all24" { try translations(n) }
            else { try workspace(group,n) }
        }
    }
}
try save("labels.jsonl", labels)
try save("screens.jsonl", screens)
