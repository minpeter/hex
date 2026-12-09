//! Labs › Clean transcript for Cohere 2 strings: the Labs card title,
//! summary, and the History verbatim diff section.
//!
//! Not yet reviewed by native speakers, like their neighbouring tables.

/// Columns: Polish, Chinese (Simplified), Japanese, German, Spanish, Ukrainian.
#[rustfmt::skip]
pub(super) const TRANSLATIONS: &[(&str, [&str; 6])] = &[
    ("Clean transcript for Cohere 2", ["Czysty transkrypt dla Cohere 2", "Cohere 2 精简转写", "Cohere 2 のクリーン文字起こし", "Bereinigtes Transkript für Cohere 2", "Transcripción limpia para Cohere 2", "Чистий транскрипт для Cohere 2"]),
    ("Cohere Transcribe 2 and 2 Nano drop filler words and false starts inside the model, and History shows removed words struck through", ["Cohere Transcribe 2 i 2 Nano usuwają wypełniacze i falstarty w modelu, a Historia pokazuje usunięte słowa przekreślone", "Cohere Transcribe 2 和 2 Nano 会在模型内去除语气词和重复停顿，历史记录中会用删除线标出被移除的词", "Cohere Transcribe 2 と 2 Nano がモデル内でフィラーや言い直しを省き、履歴では省かれた語に取り消し線を表示します", "Cohere Transcribe 2 und 2 Nano entfernen Füllwörter und Fehlstarts direkt im Modell, und der Verlauf zeigt entfernte Wörter durchgestrichen an", "Cohere Transcribe 2 y 2 Nano eliminan muletillas y falsos inicios dentro del modelo, y el Historial muestra las palabras eliminadas tachadas", "Cohere Transcribe 2 і 2 Nano прибирають слова-паразити та фальстарти в моделі, а Історія показує видалені слова закресленими"]),
    ("Verbatim diff", ["Porównanie z dosłownym", "逐字对比", "逐語との差分", "Wörtlicher Vergleich", "Diferencia literal", "Порівняння з дослівним"]),
    ("Copy verbatim", ["Kopiuj dosłownie", "复制逐字稿", "逐語をコピー", "Wörtlich kopieren", "Copiar literal", "Копіювати дослівно"]),
];

pub(super) const FRENCH: &[(&str, &str)] = &[
    (
        "Clean transcript for Cohere 2",
        "Transcription épurée pour Cohere 2",
    ),
    (
        "Cohere Transcribe 2 and 2 Nano drop filler words and false starts inside the model, and History shows removed words struck through",
        "Cohere Transcribe 2 et 2 Nano suppriment les mots de remplissage et les faux départs dans le modèle, et l'Historique affiche les mots retirés barrés",
    ),
    ("Verbatim diff", "Différence avec le mot à mot"),
    ("Copy verbatim", "Copier le mot à mot"),
];

pub(super) const PORTUGUESE: &[(&str, &str)] = &[
    (
        "Clean transcript for Cohere 2",
        "Transcrição limpa para o Cohere 2",
    ),
    (
        "Cohere Transcribe 2 and 2 Nano drop filler words and false starts inside the model, and History shows removed words struck through",
        "O Cohere Transcribe 2 e o 2 Nano removem palavras de preenchimento e falsos inícios no modelo, e o Histórico mostra as palavras removidas riscadas",
    ),
    ("Verbatim diff", "Diferença literal"),
    ("Copy verbatim", "Copiar literal"),
];

pub(super) const RUSSIAN: &[(&str, &str)] = &[
    (
        "Clean transcript for Cohere 2",
        "Чистая расшифровка для Cohere 2",
    ),
    (
        "Cohere Transcribe 2 and 2 Nano drop filler words and false starts inside the model, and History shows removed words struck through",
        "Cohere Transcribe 2 и 2 Nano убирают слова-паразиты и оговорки внутри модели, а в Истории удалённые слова показываются зачёркнутыми",
    ),
    ("Verbatim diff", "Сравнение с дословной"),
    ("Copy verbatim", "Копировать дословно"),
];

pub(super) const HUNGARIAN: &[(&str, &str)] = &[
    (
        "Clean transcript for Cohere 2",
        "Letisztított átirat a Cohere 2-höz",
    ),
    (
        "Cohere Transcribe 2 and 2 Nano drop filler words and false starts inside the model, and History shows removed words struck through",
        "A Cohere Transcribe 2 és a 2 Nano a modellen belül eltávolítja a töltelékszavakat és a megtorpanásokat, az Előzmények pedig áthúzva mutatja az eltávolított szavakat",
    ),
    ("Verbatim diff", "Szó szerinti eltérés"),
    ("Copy verbatim", "Szó szerinti másolása"),
];

pub(super) const TURKISH: &[(&str, &str)] = &[
    ("Clean transcript for Cohere 2", "Cohere 2 için temiz metin"),
    (
        "Cohere Transcribe 2 and 2 Nano drop filler words and false starts inside the model, and History shows removed words struck through",
        "Cohere Transcribe 2 ve 2 Nano, dolgu sözcüklerini ve yanlış başlangıçları model içinde kaldırır; Geçmiş kaldırılan sözcükleri üstü çizili gösterir",
    ),
    ("Verbatim diff", "Birebir fark"),
    ("Copy verbatim", "Birebir kopyala"),
];
