# Prompt for merging N transcripts of the same audio into one (tested in C:\Users\palag\asr-bench).
import os

INSTRUCTIONS = """Hai {n} trascrizioni automatiche della STESSA registrazione di una lezione universitaria in italiano
(con termini tecnici in inglese), prodotte da sistemi diversi. Ognuna ha errori diversi: parole sentite male, frasi saltate, parole inventate.

Produci UNA trascrizione unica, la più fedele possibile a ciò che è stato detto davvero:
- Per ogni passaggio scegli la formulazione più plausibile confrontando le versioni; se una versione contiene una frase che le altre hanno saltato e che è coerente col contesto, includila.
- Non riassumere, non migliorare lo stile, non aggiungere spiegazioni: deve restare una trascrizione parola per parola del parlato.
- Non inventare contenuti che non compaiono in nessuna versione.
- Dove le versioni sono tutte incomprensibili o in disaccordo senza una scelta plausibile, scrivi la forma più probabile seguita da [?].
- Interventi degli studenti preceduti da "(studente)".
- Formato: righe che iniziano con il timestamp [hh:mm:ss] (prendilo dalle versioni che lo hanno). Nessun altro testo prima o dopo.

"""


CONTEXT = """Contesto del corso: nomi, sigle e termini che possono comparire nella lezione (materiale di anni precedenti).
Usalo SOLO per scegliere la grafia giusta quando le versioni sentono male un nome o una sigla; non aggiungere
contenuti che non compaiono in nessuna versione, e non correggere ciò che il docente dice anche se diverso dal contesto.

{context}

"""


def build_prompt(versions, context=""):
    """versions: list of (name, text). context: optional Glossari/<materia>_contesto.md text."""
    body = "\n\n".join(f"=== VERSIONE {i + 1} ({name}) ===\n{text.strip()}" for i, (name, text) in enumerate(versions))
    ctx = CONTEXT.format(context=context.strip()) if context.strip() else ""
    return INSTRUCTIONS.format(n=len(versions)) + ctx + body
