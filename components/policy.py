"""Data-use policy shown to every user before any business data is displayed."""
POLICY_VERSION = "2027-01"

POLICY = {
    "English": {
        "title": "Before you start: how Lylith uses your data",
        "points": [
            "**Your data trains AI and statistical models only for the product you purchased.** The models that "
            "learn from your records (cost predictions, win rates, payment times) are used only to serve your "
            "own Lylith account.",
            "**Your data is never sold, and never given away to any other party or organization.** That is our policy.",
            "**You stay in control.** Every number shows where it came from. You can export everything, and you "
            "can delete any document; Lylith then forgets everything that came only from it.",
            "**Nothing is sent or signed for you.** Lylith recommends; quotes, emails, purchases and commitments "
            "always need your approval.",
            "**Optional AI document reading** is off by default. If you turn it on, the text of a document you "
            "import is sent to our AI provider only to extract its contents for you.",
        ],
        "agree": "I understand and agree",
        "language": "Language",
    },
    "Español": {
        "title": "Antes de empezar: cómo usa Lylith sus datos",
        "points": [
            "**Sus datos entrenan modelos de IA y estadísticos solo para el producto que usted compró.** Los modelos "
            "que aprenden de sus registros (costos, tasas de aceptación, plazos de pago) se usan únicamente para su "
            "propia cuenta de Lylith.",
            "**Sus datos nunca se venden ni se entregan a ninguna otra parte u organización.** Esa es nuestra política.",
            "**Usted mantiene el control.** Cada número muestra su origen. Puede exportar todo y eliminar cualquier "
            "documento; Lylith olvida todo lo que provenía solo de él.",
            "**Nada se envía ni se firma por usted.** Lylith recomienda; cotizaciones, correos, compras y compromisos "
            "siempre requieren su aprobación.",
            "**La lectura opcional de documentos con IA** está desactivada por defecto. Si la activa, el texto del "
            "documento importado se envía a nuestro proveedor de IA solo para extraer su contenido para usted.",
        ],
        "agree": "Entiendo y acepto",
        "language": "Idioma",
    },
}

SAFEGUARDS = [
    ("Human in the loop", "Lylith never sends quotes, emails or commitments by itself. Every action is a recommendation "
                          "the owner approves (Lylith spec: proactive intelligence is not autonomous execution)."),
    ("No personal attributes in pricing", "Models use job size, distance, dates and inquiry channel. They never use a "
                                          "customer's name, gender, ethnicity, age or neighborhood demographics."),
    ("Honest uncertainty", "Every prediction carries a 90% range and a reliability verdict. When data are too thin, Lylith "
                           "says so and asks for evidence instead of guessing."),
    ("Facts vs assumptions", "Each value is labeled known, estimated, assumed or missing, with its source and quote."),
    ("Right to delete", "Deleting a document removes everything that came only from it, including learned history."),
    ("Audit trail", "User-submitted evidence and outcomes are stored as sources with timestamps."),
]
