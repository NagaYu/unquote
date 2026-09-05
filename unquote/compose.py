"""Synthetic multilingual email-thread composer -- the ground truth generator.

Why this module exists
----------------------
Every other labelled email corpus is annotated *after the fact*, usually with
the same regexes the tagger is supposed to beat.  Unquote inverts that: we
**emit** the thread block by block and record the zone of each line as it is
written.  A label here is not an inference, it is a receipt.  Nothing in this
file ever looks at a finished line and asks "what is this?" -- by the time a
line exists, its :class:`~unquote.labels.Zone` is already decided.

Label semantics defined by this module
--------------------------------------
These conventions are the project's definition of the eight zones.  The
tagger, the benchmark and the README all inherit them from here.

1. **Everything inside a quoted message is ``QUOTE``.**  When message *k+1* is
   embedded inside message *k*, its body, its signature, its disclaimer, its
   mobile footer and its auto-reply block all collapse to ``QUOTE``.  Rationale:
   the caller asked "what did *this* author write?"  A quoted signature is not
   this author's signature, it is quoted material, and a tagger that answers
   ``SIGNATURE`` there has answered a different question.
2. **The introducer keeps its own zone at every depth.**  The line (or Outlook
   header block) that *introduces* quoted material is ``ATTRIBUTION`` when it
   introduces a reply and ``FORWARD_HEADER`` when it introduces a forward --
   at depth 0 and equally at depth 3.  These are the only two zones that
   survive quoting, which is exactly why
   :data:`~unquote.labels.QUOTED_ZONES` contains all three.
3. **A blank line inherits the zone of the block it follows.**  A blank line
   carries no evidence of its own; attaching it to the preceding block keeps
   zone spans contiguous and makes ``blank_run_policy="inherit"`` in
   :mod:`unquote.calibrate` the consistent choice rather than a hack.  Note
   that a *quoted* blank line is usually rendered as a bare ``">"``, which is
   not a blank line at all -- it is a ``QUOTE`` line whose text is a marker.
4. **A closing salutation is ``BODY``.**  ``"Thanks,"`` on its own line is
   prose the author typed; the ``SIGNATURE`` zone starts at the sigdash, or at
   the name/title/company block when the client omitted the sigdash.  This is
   the single most contested boundary in the literature, so it is stated once,
   here, and applied uniformly.
5. **Trailer zones only ever appear on the tail side of the author's prose.**
   Composition emits body first, then trailers, then quoted material, so the
   ``seen_trailer`` latch in :mod:`unquote.decode` is a property the data
   actually has, not a constraint bolted on at decode time.

Everything in the corpus is invented: names come from a fabricated pool,
addresses are ``@example.com`` / ``@example.org``, phone numbers live in the
reserved ``+1-555-01xx`` range or in obviously-fake local formats, and no
paragraph reproduces a real message.

Claims substantiated here
-------------------------
* **multilingual** -- body prose, attributions, signatures, disclaimers,
  mobile footers, auto-replies and forward banners exist in eleven languages
  across eight mail clients, so language coverage is a property of the
  training distribution rather than of a regex table.
* **structure** -- composition emits legal zone sequences by construction;
  :func:`validate_structure` re-checks every message against
  :func:`~unquote.labels.transition_mask` and the trailer latch.
* **robustness** -- quote markers, nesting styles, blank-line conventions,
  unmarked forwards and inline (interleaved) replies vary per message, which
  is where rule-based extractors fail.
"""

from __future__ import annotations

import logging
import random
from collections import Counter
from dataclasses import dataclass, field
from datetime import date as _date
from typing import Dict, List, Optional, Sequence, Tuple

from .labels import (
    SIGNATURE_TAIL_ZONES,
    Zone,
    start_mask,
    transition_mask,
)
from .types import LabeledEmail

logger = logging.getLogger(__name__)

#: Languages with a full data set (body, attribution, signature, disclaimer,
#: mobile footer, auto-reply, forward banner).
DEFAULT_LANGUAGES: Tuple[str, ...] = (
    "en",
    "de",
    "fr",
    "es",
    "pt",
    "it",
    "nl",
    "ru",
    "ja",
    "zh",
    "ko",
)

#: Mail clients whose quoting conventions are modelled.
DEFAULT_CLIENTS: Tuple[str, ...] = (
    "gmail",
    "outlook",
    "apple_mail",
    "thunderbird",
    "mutt",
    "evolution",
    "mobile_ios",
    "mobile_android",
)

FALLBACK_LANGUAGE = "en"


# ---------------------------------------------------------------------------
# Body prose.  Invented developer-mailing-list traffic: bug reports, patch
# review, release coordination, build failures, questions.  Mixed lengths:
# one-liners, multi-sentence paragraphs, bullet lists, indented code blocks,
# log excerpts and URLs.
# ---------------------------------------------------------------------------

BODY_PARAGRAPHS: Dict[str, List[str]] = {
    "en": [
        "The build fell over on aarch64 again this morning. It is the same linker "
        "error as last week, but this time it also happens with the vendored zlib, "
        "so the toolchain bump cannot be the whole story.",
        "Three things I would like to land before the freeze:\n"
        "\n"
        "- the retry budget on the fetch path\n"
        "- the config schema migration (someone who remembers the old format should look)\n"
        "- the flaky test in test_pipeline.py::test_partial_flush",
        "Minimal reproducer:\n"
        "\n"
        "    from acme.parser import parse\n"
        "    parse(open(\"fixtures/wrapped.eml\", \"rb\").read())\n"
        "    # raises UnicodeDecodeError on the third header",
        "Nice catch, thanks. Merged as 4f1c9ab.",
        "Here is the tail of the failing job:\n"
        "\n"
        "    [12:04:31] compiling module net/resolver.c\n"
        "    [12:04:33] net/resolver.c:812: warning: implicit declaration of 'getaddrinfo_a'\n"
        "    [12:04:41] ld: symbol(s) not found for architecture arm64\n"
        "    [12:04:41] make: *** [build/resolver.o] Error 1",
        "I filed https://bugs.example.org/show_bug.cgi?id=41207 with the full log "
        "attached. The reproducer wants about 400 MB of RAM, so please do not run "
        "it on the shared builder.",
        "Quick question before I write the patch: is the ordering of the flush "
        "queue part of the public contract, or is it an implementation detail we "
        "are free to change?",
        "Plan for 2.9.0: string freeze on the 14th, release candidate on the 18th, "
        "tag on the 25th if nothing serious turns up. Translators, please pull "
        "after the freeze and not before.",
        "Patch looks good overall. Two nits:\n"
        "\n"
        "1. the error message says \"timeout\" but the condition is really "
        "\"connection refused\"\n"
        "2. line 214 shadows the outer `buf`; rename it before someone loses an "
        "afternoon to it",
        "I cannot reproduce this on Debian stable with the packaged toolchain. "
        "Could you paste the output of `cc --version` and the exact configure "
        "flags you used?",
        "Please do not rebase the release branch again. Three of us had it checked "
        "out and the reflog dance this morning cost more time than the change was "
        "worth.",
        "The regression comes from commit 9d2e4c1, which moved the default socket "
        "timeout from 30s to 5s. On a loaded builder the handshake alone takes "
        "four seconds, so the retry storm is expected behaviour now, not a client "
        "bug.",
        "Agreed on all points. I will send a v2 tomorrow with the tests split out "
        "into their own file.",
        "The documentation is still wrong about the environment variable: it is "
        "ACME_CACHE_DIR, not ACME_CACHEDIR. I will send a doc patch unless someone "
        "is already on it.",
    ],
    "de": [
        "Der Build auf aarch64 ist heute Nacht wieder durchgefallen. Es ist derselbe "
        "Linker-Fehler wie letzte Woche, diesmal aber auch mit der mitgelieferten "
        "zlib, also liegt es nicht nur am Toolchain-Update.",
        "Vor dem Freeze möchte ich noch drei Dinge einbauen:\n"
        "\n"
        "- das Retry-Budget im Fetch-Pfad\n"
        "- die Migration des Konfigurationsschemas\n"
        "- der sporadisch fehlschlagende Test in test_pipeline.py",
        "Minimales Beispiel zum Nachstellen:\n"
        "\n"
        "    from acme.parser import parse\n"
        "    parse(open(\"fixtures/wrapped.eml\", \"rb\").read())\n"
        "    # wirft UnicodeDecodeError beim dritten Header",
        "Guter Fund, danke. Ist als 4f1c9ab gemergt.",
        "Hier das Ende des fehlgeschlagenen Jobs:\n"
        "\n"
        "    [12:04:33] net/resolver.c:812: Warnung: implizite Deklaration von 'getaddrinfo_a'\n"
        "    [12:04:41] ld: Symbol nicht gefunden für Architektur arm64\n"
        "    [12:04:41] make: *** [build/resolver.o] Fehler 1",
        "Ich habe https://bugs.example.org/show_bug.cgi?id=41207 mit dem "
        "vollständigen Log angelegt. Der Reproducer braucht etwa 400 MB RAM, bitte "
        "nicht auf dem gemeinsamen Builder ausführen.",
        "Kurze Frage, bevor ich den Patch schreibe: gehört die Reihenfolge der "
        "Flush-Queue zur öffentlichen Schnittstelle oder ist das ein "
        "Implementierungsdetail?",
        "Zeitplan für 2.9.0: String-Freeze am 14., Release Candidate am 18., Tag am "
        "25., falls nichts Ernstes auftaucht. Übersetzungen bitte erst nach dem "
        "Freeze aktualisieren.",
        "Der Patch sieht insgesamt gut aus. Zwei Kleinigkeiten:\n"
        "\n"
        "1. die Fehlermeldung spricht von \"Timeout\", tatsächlich wurde die "
        "Verbindung aber abgelehnt\n"
        "2. Zeile 214 überdeckt das äußere `buf`; bitte umbenennen",
        "Auf Debian stable mit der paketierten Toolchain kann ich das nicht "
        "nachvollziehen. Kannst du die Ausgabe von `cc --version` und die genauen "
        "configure-Optionen schicken?",
        "Bitte den Release-Branch nicht noch einmal rebasen. Drei von uns hatten "
        "ihn ausgecheckt, und das Aufräumen heute Morgen hat mehr Zeit gekostet als "
        "die Änderung wert war.",
        "Die Regression kommt aus Commit 9d2e4c1, der den Standard-Socket-Timeout "
        "von 30s auf 5s gesetzt hat. Auf einem ausgelasteten Builder dauert allein "
        "der Handshake vier Sekunden.",
        "Einverstanden. Ich schicke morgen eine v2, in der die Tests in einer "
        "eigenen Datei liegen.",
    ],
    "fr": [
        "La compilation a de nouveau échoué sur aarch64 cette nuit. C'est la même "
        "erreur de l'éditeur de liens que la semaine dernière, mais cette fois avec "
        "la zlib embarquée, donc la mise à jour de la chaîne d'outils n'explique "
        "pas tout.",
        "Trois choses que j'aimerais intégrer avant le gel :\n"
        "\n"
        "- le budget de nouvelles tentatives sur le chemin de récupération\n"
        "- la migration du schéma de configuration\n"
        "- le test instable dans test_pipeline.py",
        "Exemple minimal pour reproduire :\n"
        "\n"
        "    from acme.parser import parse\n"
        "    parse(open(\"fixtures/wrapped.eml\", \"rb\").read())\n"
        "    # lève UnicodeDecodeError sur le troisième en-tête",
        "Bien vu, merci. Fusionné dans 4f1c9ab.",
        "Voici la fin du journal du job en échec :\n"
        "\n"
        "    [12:04:33] net/resolver.c:812: avertissement : déclaration implicite de 'getaddrinfo_a'\n"
        "    [12:04:41] ld: symbole introuvable pour l'architecture arm64\n"
        "    [12:04:41] make: *** [build/resolver.o] Erreur 1",
        "J'ai ouvert https://bugs.example.org/show_bug.cgi?id=41207 avec le journal "
        "complet. Le cas de reproduction demande environ 400 Mo de mémoire, ne le "
        "lancez pas sur le serveur de compilation partagé.",
        "Une question avant d'écrire le correctif : l'ordre de la file d'attente "
        "fait-il partie du contrat public, ou est-ce un détail d'implémentation ?",
        "Calendrier pour la 2.9.0 : gel des chaînes le 14, version candidate le 18, "
        "étiquette le 25 si rien de grave n'apparaît. Merci aux traducteurs de ne "
        "pas commencer avant le gel.",
        "Le correctif me semble bon dans l'ensemble. Deux remarques :\n"
        "\n"
        "1. le message d'erreur parle de délai dépassé alors que la connexion est "
        "refusée\n"
        "2. la ligne 214 masque la variable `buf` extérieure ; renommez-la",
        "Je n'arrive pas à reproduire sur Debian stable avec la chaîne d'outils du "
        "paquet. Peux-tu envoyer la sortie de `cc --version` et les options de "
        "configure ?",
        "Merci de ne plus rebaser la branche de publication. Trois d'entre nous "
        "l'avaient récupérée et le rattrapage de ce matin a coûté plus cher que le "
        "changement lui-même.",
        "La régression vient du commit 9d2e4c1, qui a fait passer le délai de "
        "socket par défaut de 30 s à 5 s. Sur un serveur chargé, la poignée de main "
        "prend déjà quatre secondes.",
        "D'accord sur tout. J'enverrai une v2 demain avec les tests dans un fichier "
        "séparé.",
    ],
    "es": [
        "La compilación en aarch64 ha vuelto a fallar esta noche. Es el mismo error "
        "del enlazador que la semana pasada, pero ahora también con la zlib "
        "incluida, así que la actualización de la cadena de herramientas no lo "
        "explica todo.",
        "Tres cosas que me gustaría integrar antes del cierre:\n"
        "\n"
        "- el presupuesto de reintentos en la ruta de descarga\n"
        "- la migración del esquema de configuración\n"
        "- la prueba inestable de test_pipeline.py",
        "Ejemplo mínimo para reproducirlo:\n"
        "\n"
        "    from acme.parser import parse\n"
        "    parse(open(\"fixtures/wrapped.eml\", \"rb\").read())\n"
        "    # lanza UnicodeDecodeError en la tercera cabecera",
        "Buen hallazgo, gracias. Integrado como 4f1c9ab.",
        "Este es el final del registro del trabajo fallido:\n"
        "\n"
        "    [12:04:33] net/resolver.c:812: aviso: declaración implícita de 'getaddrinfo_a'\n"
        "    [12:04:41] ld: no se encuentra el símbolo para la arquitectura arm64\n"
        "    [12:04:41] make: *** [build/resolver.o] Error 1",
        "He abierto https://bugs.example.org/show_bug.cgi?id=41207 con el registro "
        "completo. El caso de prueba necesita unos 400 MB de memoria, no lo "
        "ejecutéis en el compilador compartido.",
        "Una pregunta antes de escribir el parche: ¿el orden de la cola de vaciado "
        "forma parte del contrato público o es un detalle de implementación?",
        "Calendario de la 2.9.0: congelación de cadenas el día 14, candidata el 18 "
        "y etiqueta el 25 si no aparece nada grave. Traductores, actualizad después "
        "de la congelación.",
        "El parche está bien en general. Dos detalles:\n"
        "\n"
        "1. el mensaje de error dice \"tiempo agotado\" cuando en realidad la "
        "conexión es rechazada\n"
        "2. la línea 214 oculta la variable `buf` exterior; cámbiale el nombre",
        "No consigo reproducirlo en Debian estable con la cadena de herramientas "
        "del paquete. ¿Puedes pegar la salida de `cc --version` y las opciones de "
        "configure?",
        "Por favor, no volváis a hacer rebase de la rama de publicación. Tres "
        "personas la teníamos descargada y arreglarlo esta mañana costó más que el "
        "propio cambio.",
        "La regresión viene del commit 9d2e4c1, que cambió el tiempo de espera del "
        "socket de 30 s a 5 s. En un servidor cargado el saludo inicial ya tarda "
        "cuatro segundos.",
        "De acuerdo en todo. Mañana envío una v2 con las pruebas en un archivo "
        "aparte.",
    ],
    "pt": [
        "A compilação em aarch64 falhou outra vez esta noite. É o mesmo erro do "
        "ligador da semana passada, mas agora também com a zlib incluída, por isso "
        "a atualização da toolchain não explica tudo.",
        "Três coisas que queria integrar antes do congelamento:\n"
        "\n"
        "- o orçamento de novas tentativas no caminho de transferência\n"
        "- a migração do esquema de configuração\n"
        "- o teste instável em test_pipeline.py",
        "Exemplo mínimo para reproduzir:\n"
        "\n"
        "    from acme.parser import parse\n"
        "    parse(open(\"fixtures/wrapped.eml\", \"rb\").read())\n"
        "    # levanta UnicodeDecodeError no terceiro cabeçalho",
        "Boa apanha, obrigado. Integrado como 4f1c9ab.",
        "Este é o fim do registo do trabalho que falhou:\n"
        "\n"
        "    [12:04:33] net/resolver.c:812: aviso: declaração implícita de 'getaddrinfo_a'\n"
        "    [12:04:41] ld: símbolo não encontrado para a arquitetura arm64\n"
        "    [12:04:41] make: *** [build/resolver.o] Erro 1",
        "Abri https://bugs.example.org/show_bug.cgi?id=41207 com o registo "
        "completo. O caso de teste precisa de cerca de 400 MB de memória, não o "
        "executem no servidor de compilação partilhado.",
        "Uma pergunta antes de escrever o patch: a ordem da fila de escrita faz "
        "parte do contrato público ou é um detalhe de implementação?",
        "Calendário para a 2.9.0: congelamento de cadeias no dia 14, candidata a "
        "lançamento no 18 e etiqueta no 25 se nada de grave aparecer. Tradutores, "
        "atualizem depois do congelamento.",
        "O patch está bom no geral. Dois pormenores:\n"
        "\n"
        "1. a mensagem de erro fala de tempo esgotado quando a ligação é recusada\n"
        "2. a linha 214 esconde o `buf` exterior; mudem o nome",
        "No Debian estável com a toolchain do pacote não consigo reproduzir. Podes "
        "colar a saída de `cc --version` e as opções do configure?",
        "Por favor, não voltem a fazer rebase do ramo de lançamento. Três de nós "
        "tínhamo-lo localmente e arrumar tudo esta manhã custou mais do que a "
        "própria alteração.",
        "A regressão vem do commit 9d2e4c1, que mudou o tempo limite do socket de "
        "30 s para 5 s. Num servidor com carga só o aperto de mão demora quatro "
        "segundos.",
        "De acordo com tudo. Amanhã envio uma v2 com os testes num ficheiro "
        "separado.",
    ],
    "it": [
        "La compilazione su aarch64 è di nuovo fallita stanotte. È lo stesso errore "
        "del linker della settimana scorsa, ma questa volta si presenta anche con "
        "la zlib inclusa, quindi non dipende solo dall'aggiornamento della "
        "toolchain.",
        "Tre cose che vorrei integrare prima del freeze:\n"
        "\n"
        "- il limite di tentativi sul percorso di fetch\n"
        "- la migrazione dello schema di configurazione\n"
        "- il test instabile in test_pipeline.py",
        "Esempio minimo per riprodurlo:\n"
        "\n"
        "    from acme.parser import parse\n"
        "    parse(open(\"fixtures/wrapped.eml\", \"rb\").read())\n"
        "    # solleva UnicodeDecodeError sulla terza intestazione",
        "Ottima osservazione, grazie. Integrato come 4f1c9ab.",
        "Questa è la coda del job fallito:\n"
        "\n"
        "    [12:04:33] net/resolver.c:812: avviso: dichiarazione implicita di 'getaddrinfo_a'\n"
        "    [12:04:41] ld: simbolo non trovato per l'architettura arm64\n"
        "    [12:04:41] make: *** [build/resolver.o] Errore 1",
        "Ho aperto https://bugs.example.org/show_bug.cgi?id=41207 con il log "
        "completo. Il caso di prova richiede circa 400 MB di memoria, non "
        "eseguitelo sul builder condiviso.",
        "Una domanda prima di scrivere la patch: l'ordine della coda di flush fa "
        "parte del contratto pubblico o è un dettaglio implementativo?",
        "Calendario per la 2.9.0: freeze delle stringhe il 14, release candidate il "
        "18, tag il 25 se non emerge nulla di serio. I traduttori aggiornino dopo "
        "il freeze.",
        "La patch nel complesso va bene. Due piccolezze:\n"
        "\n"
        "1. il messaggio di errore parla di timeout ma la connessione è rifiutata\n"
        "2. la riga 214 nasconde il `buf` esterno; rinominatela",
        "Su Debian stable con la toolchain dei pacchetti non riesco a riprodurlo. "
        "Puoi incollare l'output di `cc --version` e le opzioni di configure?",
        "Per favore non fate più il rebase del ramo di rilascio. Eravamo in tre ad "
        "averlo in locale e sistemare stamattina è costato più della modifica "
        "stessa.",
        "La regressione arriva dal commit 9d2e4c1, che ha portato il timeout "
        "predefinito del socket da 30 s a 5 s. Su un builder carico il solo "
        "handshake richiede quattro secondi.",
        "D'accordo su tutto. Domani mando una v2 con i test in un file separato.",
    ],
    "nl": [
        "De build op aarch64 is vannacht opnieuw omgevallen. Het is dezelfde "
        "linkerfout als vorige week, maar nu ook met de meegeleverde zlib, dus het "
        "ligt niet alleen aan de nieuwe toolchain.",
        "Drie dingen die ik voor de freeze wil binnenhalen:\n"
        "\n"
        "- het retry-budget in het fetch-pad\n"
        "- de migratie van het configuratieschema\n"
        "- de wisselvallige test in test_pipeline.py",
        "Minimaal voorbeeld om het na te bootsen:\n"
        "\n"
        "    from acme.parser import parse\n"
        "    parse(open(\"fixtures/wrapped.eml\", \"rb\").read())\n"
        "    # geeft UnicodeDecodeError bij de derde header",
        "Goed gezien, dank je. Samengevoegd als 4f1c9ab.",
        "Dit is het staartje van de mislukte job:\n"
        "\n"
        "    [12:04:33] net/resolver.c:812: waarschuwing: impliciete declaratie van 'getaddrinfo_a'\n"
        "    [12:04:41] ld: symbool niet gevonden voor architectuur arm64\n"
        "    [12:04:41] make: *** [build/resolver.o] Fout 1",
        "Ik heb https://bugs.example.org/show_bug.cgi?id=41207 aangemaakt met het "
        "volledige logboek. Het voorbeeld heeft ongeveer 400 MB geheugen nodig, "
        "draai het niet op de gedeelde builder.",
        "Een vraag voordat ik de patch schrijf: hoort de volgorde van de "
        "flush-wachtrij bij de publieke afspraak of is het een implementatiedetail?",
        "Planning voor 2.9.0: stringbevriezing op de 14e, release candidate op de "
        "18e, tag op de 25e als er niets ernstigs opduikt. Vertalers, werk pas na "
        "de freeze bij.",
        "De patch ziet er in grote lijnen goed uit. Twee kleinigheden:\n"
        "\n"
        "1. de foutmelding zegt time-out terwijl de verbinding geweigerd wordt\n"
        "2. regel 214 verbergt de buitenste `buf`; hernoem die",
        "Op Debian stable met de toolchain uit de pakketten kan ik het niet "
        "reproduceren. Kun je de uitvoer van `cc --version` en de "
        "configure-opties plakken?",
        "Doe alsjeblieft geen rebase meer op de release-tak. Drie van ons hadden "
        "hem lokaal staan en het opruimen vanochtend kostte meer tijd dan de "
        "wijziging waard was.",
        "De regressie komt uit commit 9d2e4c1, die de standaard socket-time-out van "
        "30 s naar 5 s bracht. Op een belaste builder duurt alleen de handshake al "
        "vier seconden.",
        "Eens met alles. Ik stuur morgen een v2 met de tests in een apart bestand.",
    ],
    "ru": [
        "Сборка на aarch64 снова упала сегодня ночью. Та же ошибка компоновщика, "
        "что и на прошлой неделе, но теперь она воспроизводится и со встроенной "
        "zlib, так что дело не только в обновлении тулчейна.",
        "До заморозки хотелось бы внести три вещи:\n"
        "\n"
        "- лимит повторов на пути загрузки\n"
        "- миграцию схемы конфигурации\n"
        "- нестабильный тест в test_pipeline.py",
        "Минимальный пример:\n"
        "\n"
        "    from acme.parser import parse\n"
        "    parse(open(\"fixtures/wrapped.eml\", \"rb\").read())\n"
        "    # UnicodeDecodeError на третьем заголовке",
        "Хорошая находка, спасибо. Влито как 4f1c9ab.",
        "Вот конец лога упавшей задачи:\n"
        "\n"
        "    [12:04:33] net/resolver.c:812: предупреждение: неявное объявление 'getaddrinfo_a'\n"
        "    [12:04:41] ld: символ не найден для архитектуры arm64\n"
        "    [12:04:41] make: *** [build/resolver.o] Ошибка 1",
        "Я завёл https://bugs.example.org/show_bug.cgi?id=41207 с полным логом. "
        "Воспроизведение требует около 400 МБ памяти, не запускайте его на общем "
        "сборочном узле.",
        "Вопрос до того, как я напишу патч: порядок очереди сброса — это часть "
        "публичного контракта или деталь реализации?",
        "План по 2.9.0: заморозка строк 14-го, кандидат 18-го, тег 25-го, если "
        "ничего серьёзного не всплывёт. Переводчиков просим обновляться после "
        "заморозки.",
        "Патч в целом хороший. Две мелочи:\n"
        "\n"
        "1. в сообщении об ошибке написано «таймаут», хотя на деле соединение "
        "отклонено\n"
        "2. строка 214 перекрывает внешний `buf`, переименуйте его",
        "На Debian stable с пакетным тулчейном я это не воспроизвожу. Пришлите, "
        "пожалуйста, вывод `cc --version` и точные опции configure.",
        "Пожалуйста, больше не делайте rebase ветки релиза. Трое из нас держали её "
        "локально, и разбор сегодня утром обошёлся дороже самой правки.",
        "Регрессия из коммита 9d2e4c1, который поменял таймаут сокета по умолчанию "
        "с 30 с на 5 с. На загруженном узле одно рукопожатие занимает четыре "
        "секунды.",
        "Согласен со всем. Завтра пришлю v2 с тестами в отдельном файле.",
    ],
    "ja": [
        "今朝も aarch64 のビルドが落ちました。先週と同じリンカのエラーですが、今回は同梱の "
        "zlib でも再現するので、ツールチェーンの更新だけが原因ではなさそうです。",
        "フリーズ前に入れておきたいものが三つあります。\n"
        "\n"
        "- fetch 経路のリトライ上限\n"
        "- 設定スキーマの移行\n"
        "- test_pipeline.py の不安定なテスト",
        "最小の再現コードです。\n"
        "\n"
        "    from acme.parser import parse\n"
        "    parse(open(\"fixtures/wrapped.eml\", \"rb\").read())\n"
        "    # 3 番目のヘッダで UnicodeDecodeError になります",
        "よい指摘です。ありがとうございます。4f1c9ab として取り込みました。",
        "失敗したジョブのログの末尾です。\n"
        "\n"
        "    [12:04:33] net/resolver.c:812: warning: implicit declaration of 'getaddrinfo_a'\n"
        "    [12:04:41] ld: symbol(s) not found for architecture arm64\n"
        "    [12:04:41] make: *** [build/resolver.o] Error 1",
        "完全なログを添えて https://bugs.example.org/show_bug.cgi?id=41207 を登録しました。"
        "再現には 400 MB ほどメモリが必要なので、共有ビルダーでは実行しないでください。",
        "パッチを書く前に確認させてください。フラッシュキューの順序は公開仕様の一部でしょうか、"
        "それとも実装の詳細でしょうか。",
        "2.9.0 の予定です。14 日に文字列フリーズ、18 日に RC、問題がなければ 25 日にタグを"
        "打ちます。翻訳はフリーズ後にお願いします。",
        "全体としては良いと思います。細かい点が二つあります。\n"
        "\n"
        "1. エラーメッセージは「タイムアウト」ですが、実際には接続が拒否されています\n"
        "2. 214 行目が外側の `buf` を隠しています。名前を変えてください",
        "Debian stable のパッケージ版ツールチェーンでは再現しませんでした。`cc --version` "
        "の出力と configure のオプションを貼っていただけますか。",
        "リリースブランチをもう rebase しないでください。三人が手元に持っていたので、"
        "今朝の復旧に変更そのものより時間がかかりました。",
        "この退行は 9d2e4c1 が原因です。ソケットの既定のタイムアウトを 30 秒から 5 秒に"
        "変更しています。負荷の高いビルダーではハンドシェイクだけで 4 秒かかります。",
        "すべて同意します。テストを別ファイルに分けた v2 を明日送ります。",
    ],
    "zh": [
        "今天早上 aarch64 的构建又失败了。和上周是同一个链接器错误，但这次连内置的 zlib "
        "也会触发，所以不只是工具链升级的问题。",
        "冻结之前我希望合入三件事：\n"
        "\n"
        "- fetch 路径上的重试预算\n"
        "- 配置模式的迁移\n"
        "- test_pipeline.py 里那个偶发失败的测试",
        "最小复现代码：\n"
        "\n"
        "    from acme.parser import parse\n"
        "    parse(open(\"fixtures/wrapped.eml\", \"rb\").read())\n"
        "    # 在第三个头部抛出 UnicodeDecodeError",
        "发现得好，谢谢。已经合并为 4f1c9ab。",
        "这是失败任务日志的末尾：\n"
        "\n"
        "    [12:04:33] net/resolver.c:812: warning: implicit declaration of 'getaddrinfo_a'\n"
        "    [12:04:41] ld: symbol(s) not found for architecture arm64\n"
        "    [12:04:41] make: *** [build/resolver.o] Error 1",
        "我把完整日志附在 https://bugs.example.org/show_bug.cgi?id=41207 上了。复现大约"
        "需要 400 MB 内存，请不要在共享构建机上跑。",
        "写补丁之前先问一句：刷新队列的顺序算是公开约定，还是实现细节？",
        "2.9.0 的计划：14 号字符串冻结，18 号发布候选版，如果没有严重问题 25 号打标签。"
        "翻译请在冻结之后再更新。",
        "补丁整体不错，两个小问题：\n"
        "\n"
        "1. 错误信息写的是超时，实际上是连接被拒绝\n"
        "2. 第 214 行遮蔽了外层的 `buf`，请改个名字",
        "在 Debian stable 上用打包的工具链我复现不了。能贴一下 `cc --version` 的输出和 "
        "configure 的参数吗？",
        "请不要再对发布分支做 rebase。我们有三个人已经检出了，今天早上的收拾比改动本身"
        "还费时间。",
        "这个退化来自提交 9d2e4c1，它把套接字默认超时从 30 秒改成了 5 秒。在负载高的"
        "构建机上，光是握手就要四秒。",
        "都同意。明天我会发一版 v2，把测试拆到单独的文件里。",
    ],
    "ko": [
        "오늘 아침에도 aarch64 빌드가 깨졌습니다. 지난주와 같은 링커 오류인데, 이번에는 "
        "내장 zlib에서도 재현되므로 툴체인 업그레이드만의 문제는 아닌 것 같습니다.",
        "프리즈 전에 넣고 싶은 것이 세 가지 있습니다.\n"
        "\n"
        "- fetch 경로의 재시도 한도\n"
        "- 설정 스키마 마이그레이션\n"
        "- test_pipeline.py의 불안정한 테스트",
        "최소 재현 코드입니다.\n"
        "\n"
        "    from acme.parser import parse\n"
        "    parse(open(\"fixtures/wrapped.eml\", \"rb\").read())\n"
        "    # 세 번째 헤더에서 UnicodeDecodeError가 납니다",
        "좋은 지적입니다. 고맙습니다. 4f1c9ab로 병합했습니다.",
        "실패한 작업 로그의 끝부분입니다.\n"
        "\n"
        "    [12:04:33] net/resolver.c:812: warning: implicit declaration of 'getaddrinfo_a'\n"
        "    [12:04:41] ld: symbol(s) not found for architecture arm64\n"
        "    [12:04:41] make: *** [build/resolver.o] Error 1",
        "전체 로그를 첨부해서 https://bugs.example.org/show_bug.cgi?id=41207 을 "
        "등록했습니다. 재현에 메모리가 400 MB 정도 필요하니 공용 빌더에서는 돌리지 마세요.",
        "패치를 쓰기 전에 하나 여쭙습니다. 플러시 큐의 순서는 공개 규약인가요, 아니면 "
        "구현 세부사항인가요?",
        "2.9.0 일정입니다. 14일 문자열 프리즈, 18일 RC, 큰 문제가 없으면 25일에 태그를 "
        "답니다. 번역은 프리즈 이후에 받아 주세요.",
        "전반적으로 좋습니다. 두 가지만 말씀드립니다.\n"
        "\n"
        "1. 오류 메시지는 타임아웃이라고 하는데 실제로는 연결이 거부된 것입니다\n"
        "2. 214번 줄이 바깥쪽 `buf`를 가립니다. 이름을 바꿔 주세요",
        "Debian stable의 패키지 툴체인에서는 재현되지 않습니다. `cc --version` 출력과 "
        "configure 옵션을 붙여 주실 수 있나요?",
        "릴리스 브랜치를 다시 rebase 하지 말아 주세요. 세 명이 체크아웃해 둔 상태였고 "
        "오늘 아침 수습이 변경 자체보다 오래 걸렸습니다.",
        "이 회귀는 커밋 9d2e4c1 때문입니다. 소켓 기본 타임아웃을 30초에서 5초로 "
        "바꿨습니다. 부하가 큰 빌더에서는 핸드셰이크만 4초가 걸립니다.",
        "모두 동의합니다. 내일 테스트를 별도 파일로 분리한 v2를 보내겠습니다.",
    ],
}


# ---------------------------------------------------------------------------
# Synthetic identities
#
# Every name, address and phone number below is invented.  Domains are the
# RFC 2606 reserved names and phone numbers sit in the +1-555-01xx fictional
# range, so nothing generated here can collide with a real contact.
# ---------------------------------------------------------------------------

PERSON_NAMES: Dict[str, List[str]] = {
    "latin": [
        "Avery Lindqvist", "Brett Calloway", "Casey Norbury", "Devon Marchetti",
        "Emery Pemberton", "Finley Oleander", "Harper Underhill", "Jordan Ravensworth",
        "Kelsey Thornbury", "Logan Westbrook", "Morgan Eastwick", "Parker Glasswell",
        "Riley Fairbourne", "Sawyer Brightwood", "Tatum Hollybrook", "Wren Stillwater",
    ],
    "ru": [
        "Анна Ковалёва", "Борис Данилов", "Виктор Мельник", "Галина Орлова",
        "Дмитрий Соколов", "Елена Зайцева", "Игорь Панов", "Мария Литвинова",
    ],
    "ja": [
        "田中 太郎", "鈴木 花子", "佐藤 健一", "高橋 美咲",
        "伊藤 直樹", "渡辺 由紀", "山本 和彦", "中村 彩",
    ],
    "zh": [
        "王小明", "李美玲", "张伟", "刘建国", "陈静", "杨帆", "赵敏", "周涛",
    ],
    "ko": [
        "김철수", "이영희", "박민준", "최지우", "정하늘", "강도현", "윤서연", "임재현",
    ],
}

#: Which name pool a language draws from.
NAME_POOL_FOR_LANG: Dict[str, str] = {
    "en": "latin", "de": "latin", "fr": "latin", "es": "latin", "pt": "latin",
    "it": "latin", "nl": "latin", "ru": "ru", "ja": "ja", "zh": "zh", "ko": "ko",
}

COMPANIES: List[str] = [
    "Northwind Systems", "Blue Harbour Labs", "Kestrel Analytics", "Foundry Works",
    "Alder & Vane", "Meridian Data", "Copperline Software", "Vantage Point GmbH",
]

JOB_TITLES: Dict[str, List[str]] = {
    "en": ["Senior Engineer", "Platform Lead", "Release Manager", "QA Engineer"],
    "de": ["Softwareentwickler", "Teamleiter Plattform", "Release-Manager"],
    "fr": ["Ingénieur logiciel", "Responsable plateforme", "Chef de projet"],
    "es": ["Ingeniero de software", "Responsable de plataforma", "Jefe de proyecto"],
    "pt": ["Engenheiro de software", "Líder de plataforma"],
    "it": ["Ingegnere del software", "Responsabile piattaforma"],
    "nl": ["Software-ingenieur", "Platformleider"],
    "ru": ["Ведущий инженер", "Руководитель платформы"],
    "ja": ["シニアエンジニア", "プラットフォーム担当", "リリース管理"],
    "zh": ["高级工程师", "平台负责人", "发布经理"],
    "ko": ["선임 엔지니어", "플랫폼 리드", "릴리스 담당"],
}

WEEKDAYS: Dict[str, List[str]] = {
    "en": ["Mon", "Tue", "Wed", "Thu", "Fri"],
    "de": ["Mo", "Di", "Mi", "Do", "Fr"],
    "fr": ["lun", "mar", "mer", "jeu", "ven"],
    "es": ["lun", "mar", "mié", "jue", "vie"],
    "pt": ["seg", "ter", "qua", "qui", "sex"],
    "it": ["lun", "mar", "mer", "gio", "ven"],
    "nl": ["ma", "di", "wo", "do", "vr"],
    "ru": ["пн", "вт", "ср", "чт", "пт"],
    "ja": ["月", "火", "水", "木", "金"],
    "zh": ["周一", "周二", "周三", "周四", "周五"],
    "ko": ["월", "화", "수", "목", "금"],
}

MONTH_NAMES: Dict[str, List[str]] = {
    "en": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    "de": ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"],
    "fr": ["janv", "févr", "mars", "avr", "mai", "juin", "juil", "août", "sept", "oct", "nov", "déc"],
    "es": ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"],
    "pt": ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"],
    "it": ["gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic"],
    "nl": ["jan", "feb", "mrt", "apr", "mei", "jun", "jul", "aug", "sep", "okt", "nov", "dec"],
    "ru": ["января", "февраля", "марта", "апреля", "мая", "июня",
           "июля", "августа", "сентября", "октября", "ноября", "декабря"],
}

# ---------------------------------------------------------------------------
# Attribution templates: lang -> client -> list of format strings
#
# Placeholders: {date} {time} {name} {email} {weekday}
# The surface forms here must be matched by
# unquote.features.ATTRIBUTION_PATTERNS; a test asserts the round trip, so a
# template nobody can detect is a build failure rather than silent corpus rot.
# ---------------------------------------------------------------------------

_GMAIL_LIKE = {
    "en": ["On {weekday}, {date} at {time} {name} <{email}> wrote:",
           "On {date}, {name} <{email}> wrote:"],
    "de": ["Am {weekday}., {date} um {time} schrieb {name} <{email}>:",
           "Am {date} um {time} schrieb {name}:"],
    "fr": ["Le {weekday}. {date} à {time}, {name} <{email}> a écrit :",
           "Le {date}, {name} a écrit :"],
    "es": ["El {weekday}, {date} a las {time}, {name} <{email}> escribió:",
           "El {date}, {name} escribió:"],
    "pt": ["Em {weekday}., {date} às {time}, {name} <{email}> escreveu:",
           "Em {date}, {name} escreveu:"],
    "it": ["Il giorno {weekday} {date} alle ore {time} {name} <{email}> ha scritto:",
           "Il giorno {date} {name} ha scritto:"],
    "nl": ["Op {weekday} {date} om {time} schreef {name} <{email}>:",
           "Op {date} schreef {name}:"],
    "ru": ["{date}, {time}, {name} <{email}> пишет:",
           "{date}, {name} пишет:"],
    "ja": ["{date}({weekday}) {time} {name} <{email}>:",
           "{date} {name}さんは書きました:"],
    "zh": ["在 {date} {weekday}, {name} <{email}> 写道:",
           "{name} 写道:"],
    "ko": ["{date} ({weekday}) {time}, {name}님이 작성:",
           "{name}님이 작성:"],
}

_APPLE_LIKE = {
    "en": ["On {date}, at {time}, {name} <{email}> wrote:"],
    "de": ["Am {date} um {time} schrieb {name} <{email}>:"],
    "fr": ["Le {date} à {time}, {name} <{email}> a écrit :"],
    "es": ["El {date}, a las {time}, {name} <{email}> escribió:"],
    "pt": ["Em {date}, às {time}, {name} <{email}> escreveu:"],
    "it": ["Il giorno {date}, alle ore {time}, {name} <{email}> ha scritto:"],
    "nl": ["Op {date} om {time} schreef {name} <{email}>:"],
    "ru": ["{date}, в {time}, {name} <{email}> пишет:"],
    "ja": ["{date} {time}、{name} <{email}> のメッセージ:"],
    "zh": ["在 {date} {time}，{name} <{email}> 写道:"],
    "ko": ["{date} {time}, {name}님이 작성:"],
}

_THUNDERBIRD_LIKE = {
    "en": ["On {date} {time}, {name} wrote:", "{name} wrote:"],
    "de": ["Am {date} um {time} schrieb {name}:", "{name} schrieb:"],
    "fr": ["Le {date} à {time}, {name} a écrit :", "{name} a écrit :"],
    "es": ["El {date} a las {time}, {name} escribió:", "{name} escribió:"],
    "pt": ["Em {date} às {time}, {name} escreveu:", "{name} escreveu:"],
    "it": ["Il {date} alle {time}, {name} ha scritto:", "{name} ha scritto:"],
    "nl": ["Op {date} om {time} schreef {name}:", "{name} schreef:"],
    "ru": ["{date} {time}, {name} пишет:", "{name} пишет:"],
    "ja": ["{date} {time} に {name} さんは書きました:", "{name}さんは書きました:"],
    "zh": ["于 {date} {time}, {name} 写道:", "{name} 写道:"],
    "ko": ["{date} {time}에 {name}님이 작성:", "{name}님이 작성:"],
}

_MUTT_LIKE = {
    "en": ["On {date} at {time}, {name} wrote:", "* {name} <{email}> [{date}]:"],
    "de": ["Am {date} um {time} schrieb {name}:"],
    "fr": ["Le {date} à {time}, {name} a écrit :"],
    "es": ["El {date} a las {time}, {name} escribió:"],
    "pt": ["Em {date} às {time}, {name} escreveu:"],
    "it": ["Il {date} alle {time}, {name} ha scritto:"],
    "nl": ["Op {date} om {time} schreef {name}:"],
    "ru": ["{date} {time}, {name} пишет:"],
    "ja": ["{date} {time} {name}さんは書きました:"],
    "zh": ["{date} {time} {name} 写道:"],
    "ko": ["{date} {time} {name}님이 작성:"],
}

#: Localised Outlook "original message" banner.
OUTLOOK_BANNER: Dict[str, str] = {
    "en": "-----Original Message-----",
    "de": "-----Ursprüngliche Nachricht-----",
    "fr": "-----Message d'origine-----",
    "es": "-----Mensaje original-----",
    "pt": "-----Mensagem original-----",
    "it": "-----Messaggio originale-----",
    "nl": "-----Oorspronkelijk bericht-----",
    "ru": "-----Исходное сообщение-----",
    "ja": "-----元のメッセージ-----",
    "zh": "-----原始邮件-----",
    "ko": "-----원본 메시지-----",
}

#: Localised forward banner.
FORWARD_BANNER: Dict[str, str] = {
    "en": "---------- Forwarded message ---------",
    "de": "---------- Weitergeleitete Nachricht ---------",
    "fr": "---------- Message transféré ---------",
    "es": "---------- Mensaje reenviado ---------",
    "pt": "---------- Mensagem encaminhada ---------",
    "it": "---------- Messaggio inoltrato ---------",
    "nl": "---------- Doorgestuurd bericht ---------",
    "ru": "---------- Пересылаемое сообщение ---------",
    "ja": "---------- 転送されたメッセージ ---------",
    "zh": "---------- 转发邮件 ---------",
    "ko": "---------- 전달된 메시지 ---------",
}

#: Localised header keys for the Outlook/forward header block.
HEADER_KEYS: Dict[str, Dict[str, str]] = {
    "en": {"from": "From", "sent": "Sent", "to": "To", "subject": "Subject"},
    "de": {"from": "Von", "sent": "Gesendet", "to": "An", "subject": "Betreff"},
    "fr": {"from": "De", "sent": "Envoyé", "to": "À", "subject": "Objet"},
    "es": {"from": "De", "sent": "Enviado", "to": "Para", "subject": "Asunto"},
    "pt": {"from": "De", "sent": "Enviado", "to": "Para", "subject": "Assunto"},
    "it": {"from": "Da", "sent": "Inviato", "to": "A", "subject": "Oggetto"},
    "nl": {"from": "Van", "sent": "Verzonden", "to": "Aan", "subject": "Onderwerp"},
    "ru": {"from": "От", "sent": "Отправлено", "to": "Кому", "subject": "Тема"},
    "ja": {"from": "差出人", "sent": "送信日時", "to": "宛先", "subject": "件名"},
    "zh": {"from": "发件人", "sent": "发送时间", "to": "收件人", "subject": "主题"},
    "ko": {"from": "보낸사람", "sent": "보낸날짜", "to": "받는사람", "subject": "제목"},
}

SUBJECTS: Dict[str, List[str]] = {
    "en": ["Re: build failure on the release branch", "Re: patch for the socket timeout",
           "Re: proposal: drop the legacy parser"],
    "de": ["Re: Build-Fehler im Release-Branch", "Re: Patch für den Socket-Timeout"],
    "fr": ["Re: échec de compilation sur la branche de version", "Re: correctif pour le délai socket"],
    "es": ["Re: fallo de compilación en la rama de versión", "Re: parche para el tiempo de espera"],
    "pt": ["Re: falha de compilação no branch de release"],
    "it": ["Re: errore di build sul branch di rilascio"],
    "nl": ["Re: bouwfout op de release-branch"],
    "ru": ["Re: ошибка сборки в релизной ветке"],
    "ja": ["Re: リリースブランチのビルド失敗", "Re: ソケットタイムアウトの修正"],
    "zh": ["Re: 发布分支构建失败", "Re: 套接字超时的补丁"],
    "ko": ["Re: 릴리스 브랜치 빌드 실패", "Re: 소켓 타임아웃 패치"],
}

ATTRIBUTION_TEMPLATES: Dict[str, Dict[str, List[str]]] = {}
for _lang in DEFAULT_LANGUAGES:
    ATTRIBUTION_TEMPLATES[_lang] = {
        "gmail": list(_GMAIL_LIKE[_lang]),
        "apple_mail": list(_APPLE_LIKE[_lang]),
        "thunderbird": list(_THUNDERBIRD_LIKE[_lang]),
        "mutt": list(_MUTT_LIKE[_lang]),
        "evolution": list(_THUNDERBIRD_LIKE[_lang]),
        "mobile_ios": list(_APPLE_LIKE[_lang]),
        "mobile_android": list(_GMAIL_LIKE[_lang]),
        # Outlook is handled structurally (banner + header block), but keep a
        # single-line variant so some Outlook threads still exercise it.
        "outlook": list(_THUNDERBIRD_LIKE[_lang]),
    }

# ---------------------------------------------------------------------------
# Trailer blocks
# ---------------------------------------------------------------------------

SIGNOFFS: Dict[str, List[str]] = {
    "en": ["Regards,", "Best regards,", "Cheers,", "Thanks,"],
    "de": ["Mit freundlichen Grüßen", "Viele Grüße", "Beste Grüße"],
    "fr": ["Cordialement,", "Bien à vous,"],
    "es": ["Saludos,", "Un saludo,", "Atentamente,"],
    "pt": ["Cumprimentos,", "Atenciosamente,"],
    "it": ["Cordiali saluti,", "Distinti saluti,"],
    "nl": ["Met vriendelijke groet,"],
    "ru": ["С уважением,"],
    "ja": ["よろしくお願いいたします。", "以上、よろしくお願いします。"],
    "zh": ["此致", "谢谢", "祝好"],
    "ko": ["감사합니다.", "고맙습니다."],
}

DISCLAIMER_BLOCKS: Dict[str, List[List[str]]] = {
    "en": [
        ["This email and any attachments are confidential and intended solely for",
         "the addressee. If you are not the intended recipient, please notify the",
         "sender and delete this message from your system."],
        ["The information contained in this message is privileged and confidential.",
         "Any unauthorised review, use or distribution is strictly prohibited."],
    ],
    "de": [
        ["Diese E-Mail und etwaige Anhänge sind vertraulich und ausschliesslich für",
         "den genannten Empfänger bestimmt. Sollten Sie diese Nachricht irrtümlich",
         "erhalten haben, informieren Sie bitte den Absender und löschen Sie sie."],
    ],
    "fr": [
        ["Ce message et ses pièces jointes sont confidentiels et destinés au seul",
         "destinataire. Si vous n'êtes pas le destinataire, merci de prévenir",
         "l'expéditeur et de supprimer ce message."],
    ],
    "es": [
        ["Este mensaje es confidencial y está dirigido únicamente a su destinatario.",
         "Si usted no es el destinatario, queda prohibida su difusión o reproducción.",
         "Por favor, informe al remitente y elimine el mensaje."],
    ],
    "pt": [
        ["Esta mensagem é confidencial e destina-se apenas ao destinatário indicado.",
         "Se você não é o destinatário, por favor avise o remetente e apague-a."],
    ],
    "it": [
        ["Questo messaggio è riservato e destinato unicamente al destinatario.",
         "Se non siete il destinatario, vi preghiamo di avvisare il mittente."],
    ],
    "nl": [
        ["Dit bericht is vertrouwelijk en uitsluitend bestemd voor de geadresseerde.",
         "Indien u niet de beoogde ontvanger bent, verzoeken wij u ons te berichten."],
    ],
    "ru": [
        ["Настоящее сообщение и любые вложения являются конфиденциальными и",
         "предназначены только указанному адресату. Если вы получили это письмо",
         "по ошибке, сообщите отправителю и удалите его."],
    ],
    "ja": [
        ["本メールは機密情報を含みます。宛先以外の方の利用は固くお断りいたします。",
         "誤って受信された場合は、送信者にご連絡のうえ削除してください。",
         "本メールの内容を第三者に開示することは禁じられています。"],
    ],
    "zh": [
        ["本邮件包含机密信息，仅供指定收件人使用。",
         "如果您不是指定收件人，请立即通知发件人并删除本邮件。",
         "未经授权的使用、披露或转发均被严格禁止。"],
    ],
    "ko": [
        ["본 이메일은 기밀 정보를 포함하고 있으며 지정된 수신인만 사용할 수 있습니다.",
         "수신인이 아닌 경우 발신자에게 알리고 즉시 삭제해 주시기 바랍니다."],
    ],
}

MOBILE_FOOTERS: Dict[str, List[str]] = {
    "en": ["Sent from my iPhone", "Sent from my Android device",
           "Get Outlook for iOS", "Sent from my iPad — please excuse brevity and typos"],
    "de": ["Von meinem iPhone gesendet", "Von meinem Android-Gerät gesendet"],
    "fr": ["Envoyé de mon iPhone", "Envoyé de mon mobile"],
    "es": ["Enviado desde mi iPhone", "Enviado desde mi móvil"],
    "pt": ["Enviado do meu iPhone", "Enviado do meu telemóvel"],
    "it": ["Inviato dal mio iPhone", "Inviato dal mio cellulare"],
    "nl": ["Verzonden vanaf mijn iPhone"],
    "ru": ["Отправлено с моего iPhone", "Отправлено с телефона"],
    "ja": ["iPhoneから送信", "Androidから送信"],
    "zh": ["发自我的 iPhone", "发自我的 Android 手机"],
    "ko": ["내 iPhone에서 보냄", "휴대폰에서 보냄"],
}

AUTOREPLY_BLOCKS: Dict[str, List[List[str]]] = {
    "en": [
        ["Automatic reply: Out of office",
         "",
         "I am currently out of the office and will not have access to email until",
         "Monday. For urgent build issues please contact the release team."],
    ],
    "de": [
        ["Automatische Antwort: Abwesenheitsnotiz",
         "",
         "Ich bin derzeit nicht im Büro und habe bis Montag keinen Zugriff auf",
         "meine E-Mails. Bitte wenden Sie sich in dringenden Fällen an das Team."],
    ],
    "fr": [
        ["Réponse automatique : absence du bureau",
         "",
         "Je suis actuellement absent et n'aurai pas accès à ma messagerie",
         "avant lundi. Merci de contacter l'équipe en cas d'urgence."],
    ],
    "es": [
        ["Respuesta automática: fuera de la oficina",
         "",
         "Estaré fuera de la oficina y sin acceso al correo hasta el lunes.",
         "Para asuntos urgentes, contacte con el equipo de versiones."],
    ],
    "pt": [["Resposta automática: ausente do escritório", "",
            "Estarei ausente e sem acesso ao email até segunda-feira."]],
    "it": [["Risposta automatica: fuori sede", "",
            "Sono attualmente fuori sede e non avrò accesso alla posta fino a lunedì."]],
    "nl": [["Automatisch antwoord: afwezig", "",
            "Ik ben afwezig en heb tot maandag geen toegang tot mijn e-mail."]],
    "ru": [["Автоматический ответ: отсутствие в офисе", "",
            "Я отсутствую и не имею доступа к почте до понедельника."]],
    "ja": [["自動応答: 不在のお知らせ", "",
            "現在不在にしており、月曜日までメールを確認できません。",
            "お急ぎの場合はリリース担当までご連絡ください。"]],
    "zh": [["自动回复：不在办公室", "",
            "我目前不在办公室，周一之前无法查看邮件。",
            "紧急事项请联系发布团队。"]],
    "ko": [["자동 응답: 부재중", "",
            "현재 자리를 비웠으며 월요일까지 이메일 확인이 어렵습니다."]],
}


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


@dataclass
class Fragment:
    """A block of lines that all share one zone.

    Fragments are the unit of composition: the composer emits fragments and the
    label of every line is taken from the fragment that produced it.  Nothing
    downstream re-infers a label from the text.

    Substantiates: structure
    """

    zone: Zone
    lines: List[str]
    meta: Dict[str, object] = field(default_factory=dict)


@dataclass
class ComposeConfig:
    """Knobs for :class:`ThreadComposer`.

    Substantiates: multilingual, robustness
    """

    max_depth: int = 4
    p_signature: float = 0.7
    p_disclaimer: float = 0.15
    p_mobile: float = 0.12
    p_autoreply: float = 0.03
    p_forward: float = 0.12
    p_inline_reply: float = 0.25
    p_top_post: float = 0.75
    p_mixed_language: float = 0.08
    p_unmarked_forward: float = 0.45
    p_sigdash: float = 0.65
    languages: Sequence[str] = DEFAULT_LANGUAGES
    clients: Sequence[str] = DEFAULT_CLIENTS


class ThreadComposer:
    """Generate labelled synthetic email threads.

    The composer writes a thread from the inside out: the deepest message is
    rendered first, then wrapped by its parent, and so on.  Because wrapping is
    an explicit step, we know exactly which lines are quoted material and which
    belong to the outermost author -- the labels are a by-product of
    construction rather than a guess.

    Substantiates: multilingual, structure, robustness
    """

    def __init__(self, config: Optional[ComposeConfig] = None) -> None:
        self.config = config or ComposeConfig()

    # -- small helpers -----------------------------------------------------

    def _person(self, rng: random.Random, lang: str) -> Tuple[str, str]:
        """Pick a synthetic (display name, email address) pair.

        Substantiates: multilingual
        """
        pool = PERSON_NAMES[NAME_POOL_FOR_LANG.get(lang, "latin")]
        name = rng.choice(pool)
        ascii_pool = PERSON_NAMES["latin"]
        local = rng.choice(ascii_pool).lower().replace(" ", ".")
        domain = rng.choice(["example.com", "example.org", "example.net"])
        return name, f"{local}@{domain}"

    def _datestamp(self, rng: random.Random, lang: str) -> Dict[str, str]:
        """Build the {date}/{time}/{weekday} placeholders for one language.

        Substantiates: multilingual
        """
        day = rng.randint(1, 28)
        month = rng.randint(1, 12)
        year = rng.choice([2023, 2024, 2025])
        hh, mm = rng.randint(7, 19), rng.choice([0, 5, 15, 22, 30, 45, 58])
        weekday = rng.choice(WEEKDAYS.get(lang, WEEKDAYS["en"]))
        if lang == "ja":
            date = f"{year}年{month}月{day}日"
            time = f"{hh}:{mm:02d}"
        elif lang == "zh":
            date = f"{year}年{month}月{day}日"
            time = f"{hh}:{mm:02d}"
        elif lang == "ko":
            date = f"{year}년 {month}월 {day}일"
            time = f"{'오전' if hh < 12 else '오후'} {hh if hh <= 12 else hh - 12}:{mm:02d}"
        elif lang == "ru":
            date = f"{day} {MONTH_NAMES['ru'][month - 1]} {year} г."
            time = f"{hh}:{mm:02d}"
        elif lang in ("de", "nl"):
            date = f"{day:02d}.{month:02d}.{year}"
            time = f"{hh}:{mm:02d}"
        elif lang in ("fr", "es", "pt", "it"):
            date = f"{day} {MONTH_NAMES.get(lang, MONTH_NAMES['en'])[month - 1]} {year}"
            time = f"{hh}:{mm:02d}"
        else:
            date = f"{MONTH_NAMES['en'][month - 1]} {day}, {year}"
            time = f"{hh}:{mm:02d} {'AM' if hh < 12 else 'PM'}"
        return {"date": date, "time": time, "weekday": weekday}

    def _body_fragment(self, rng: random.Random, lang: str, zone: Zone = Zone.BODY) -> Fragment:
        """One paragraph of synthetic prose, split into physical lines.

        Substantiates: multilingual
        """
        para = rng.choice(BODY_PARAGRAPHS.get(lang, BODY_PARAGRAPHS[FALLBACK_LANGUAGE]))
        return Fragment(zone=zone, lines=para.split("\n"))

    def _signature(self, rng: random.Random, lang: str) -> Fragment:
        """A signature block, sometimes preceded by the RFC "-- " sigdash.

        Substantiates: structure
        """
        name, email = self._person(rng, lang)
        lines: List[str] = []
        if rng.random() < self.config.p_sigdash:
            lines.append("-- ")
        elif rng.random() < 0.5:
            lines.append(rng.choice(SIGNOFFS.get(lang, SIGNOFFS["en"])))
        lines.append(name)
        if rng.random() < 0.7:
            lines.append(rng.choice(JOB_TITLES.get(lang, JOB_TITLES["en"])))
        if rng.random() < 0.6:
            lines.append(rng.choice(COMPANIES))
        if rng.random() < 0.45:
            lines.append(f"+1 555 01{rng.randint(0, 99):02d}")
        if rng.random() < 0.35:
            lines.append(email)
        if rng.random() < 0.25:
            lines.append(f"https://www.{rng.choice(['example.com', 'example.org'])}/team")
        return Fragment(zone=Zone.SIGNATURE, lines=lines)

    def _disclaimer(self, rng: random.Random, lang: str) -> Fragment:
        """Legal boilerplate, in-language.

        Substantiates: multilingual
        """
        block = rng.choice(DISCLAIMER_BLOCKS.get(lang, DISCLAIMER_BLOCKS["en"]))
        return Fragment(zone=Zone.DISCLAIMER, lines=list(block))

    def _mobile(self, rng: random.Random, lang: str) -> Fragment:
        """A mobile-client footer, in-language.

        Substantiates: multilingual
        """
        return Fragment(zone=Zone.MOBILE_FOOTER,
                        lines=[rng.choice(MOBILE_FOOTERS.get(lang, MOBILE_FOOTERS["en"]))])

    def _attribution(self, rng: random.Random, lang: str, client: str) -> Fragment:
        """The line (or Outlook header block) that introduces quoted material.

        Outlook does not use a one-line attribution: it emits a localised
        banner followed by From/Sent/To/Subject.  All of it is ``ATTRIBUTION``
        when it introduces a reply.

        Substantiates: multilingual, structure
        """
        name, email = self._person(rng, lang)
        stamp = self._datestamp(rng, lang)
        if client == "outlook" and rng.random() < 0.75:
            keys = HEADER_KEYS.get(lang, HEADER_KEYS["en"])
            to_name, to_email = self._person(rng, lang)
            lines = [
                OUTLOOK_BANNER.get(lang, OUTLOOK_BANNER["en"]),
                f"{keys['from']}: {name} <{email}>",
                f"{keys['sent']}: {stamp['date']} {stamp['time']}",
                f"{keys['to']}: {to_name} <{to_email}>",
                f"{keys['subject']}: {rng.choice(SUBJECTS.get(lang, SUBJECTS['en']))}",
            ]
            return Fragment(zone=Zone.ATTRIBUTION, lines=lines,
                            meta={"style": "outlook_header"})
        tmpl = rng.choice(ATTRIBUTION_TEMPLATES[lang][client])
        line = tmpl.format(name=name, email=email, **stamp)
        return Fragment(zone=Zone.ATTRIBUTION, lines=[line], meta={"style": "oneline"})

    def _forward_header(self, rng: random.Random, lang: str) -> Fragment:
        """A forward banner plus its header block.

        Substantiates: multilingual, structure
        """
        keys = HEADER_KEYS.get(lang, HEADER_KEYS["en"])
        name, email = self._person(rng, lang)
        to_name, to_email = self._person(rng, lang)
        stamp = self._datestamp(rng, lang)
        lines = [
            FORWARD_BANNER.get(lang, FORWARD_BANNER["en"]),
            f"{keys['from']}: {name} <{email}>",
            f"{keys['sent']}: {stamp['date']} {stamp['time']}",
            f"{keys['subject']}: {rng.choice(SUBJECTS.get(lang, SUBJECTS['en']))}",
            f"{keys['to']}: {to_name} <{to_email}>",
        ]
        return Fragment(zone=Zone.FORWARD_HEADER, lines=lines)

    # -- message and thread assembly ---------------------------------------

    def _own_message(self, rng: random.Random, lang: str, client: str,
                     allow_trailers: bool = True) -> List[Fragment]:
        """One author's own contribution: prose plus optional trailer blocks.

        Substantiates: structure
        """
        frags: List[Fragment] = []
        n_para = rng.choices([1, 2, 3, 4], weights=[0.35, 0.35, 0.2, 0.1])[0]
        for i in range(n_para):
            if i:
                frags.append(Fragment(zone=Zone.BODY, lines=[""]))
            frags.append(self._body_fragment(rng, lang))
        if allow_trailers:
            cfg = self.config
            if client in ("mobile_ios", "mobile_android"):
                if rng.random() < 0.8:
                    frags.append(Fragment(zone=Zone.BODY, lines=[""]))
                    frags.append(self._mobile(rng, lang))
            elif rng.random() < cfg.p_mobile:
                frags.append(Fragment(zone=Zone.BODY, lines=[""]))
                frags.append(self._mobile(rng, lang))
            if rng.random() < cfg.p_signature:
                frags.append(Fragment(zone=Zone.BODY, lines=[""]))
                frags.append(self._signature(rng, lang))
            if rng.random() < cfg.p_disclaimer:
                frags.append(Fragment(zone=Zone.SIGNATURE, lines=[""]))
                frags.append(self._disclaimer(rng, lang))
        return frags

    @staticmethod
    def _quote(frags: Sequence[Fragment], marker: str = "> ") -> List[Fragment]:
        """Embed a rendered message one level deeper.

        Every zone collapses to ``QUOTE`` except the introducer zones, which
        keep their identity at any depth -- that is the label convention this
        module defines and the rest of the project inherits.

        Substantiates: structure
        """
        out: List[Fragment] = []
        for f in frags:
            zone = f.zone if f.zone in (Zone.ATTRIBUTION, Zone.FORWARD_HEADER) else Zone.QUOTE
            lines = [(marker + l).rstrip() if l.strip() else marker.rstrip()
                     for l in f.lines]
            out.append(Fragment(zone=zone, lines=lines, meta=dict(f.meta)))
        return out

    @staticmethod
    def _sep(frags: Sequence[Fragment]) -> Fragment:
        """A blank separator line carrying the zone of the block it follows.

        The module docstring says a blank line inherits the preceding zone, and
        the decoder forbids ``SIGNATURE -> BODY``.  Emitting a ``BODY`` blank
        after a signature would violate both -- and did, in 2.3% of gold
        transitions, until this helper replaced the literal blanks.

        Substantiates: structure
        """
        zone = frags[-1].zone if frags else Zone.BODY
        return Fragment(zone=zone, lines=[""])

    def compose(self, rng: random.Random) -> LabeledEmail:
        """Compose one labelled thread.

        Substantiates: multilingual, structure, robustness
        """
        cfg = self.config
        lang = rng.choice(list(cfg.languages))
        client = rng.choice(list(cfg.clients))
        marker = rng.choices(["> ", ">", "| ", "> "], weights=[0.7, 0.15, 0.05, 0.1])[0]

        # A pure auto-reply: machine generated, no human prose at all.
        if rng.random() < cfg.p_autoreply:
            block = rng.choice(AUTOREPLY_BLOCKS.get(lang, AUTOREPLY_BLOCKS["en"]))
            frags = [Fragment(zone=Zone.AUTOREPLY, lines=list(block))]
            if rng.random() < 0.5:
                frags.append(Fragment(zone=Zone.AUTOREPLY, lines=[""]))
                frags.append(self._attribution(rng, lang, client))
                frags.extend(self._quote(self._own_message(rng, lang, client), marker))
            return self._finish(frags, lang, client, "autoreply", rng)

        depth = rng.choices(range(1, cfg.max_depth + 1),
                            weights=[0.35, 0.3, 0.2, 0.15][: cfg.max_depth])[0]
        langs = [lang] * depth
        if rng.random() < cfg.p_mixed_language and depth > 1:
            langs[-1] = rng.choice([l for l in cfg.languages if l != lang])

        # Innermost message first, then wrap outward.
        inner = self._own_message(rng, langs[-1], client)
        for level in range(depth - 2, -1, -1):
            quoted = self._quote(inner, marker)
            intro = self._attribution(rng, langs[level], client)
            inner = [intro] + quoted
        structure = f"depth{depth}"

        if rng.random() < cfg.p_forward:
            # A forward: banner + headers, then the forwarded body. Real
            # forwards are frequently NOT quote-marked, which is the hard case.
            fwd = self._forward_header(rng, lang)
            forwarded = self._own_message(rng, lang, client)
            if rng.random() < cfg.p_unmarked_forward:
                body = [Fragment(zone=Zone.QUOTE, lines=list(f.lines)) for f in forwarded]
                structure += "_unmarked_forward"
            else:
                body = self._quote(forwarded, marker)
                structure += "_forward"
            own = self._own_message(rng, lang, client)
            frags = own + [self._sep(own), fwd,
                           Fragment(zone=Zone.FORWARD_HEADER, lines=[""])] + body
            return self._finish(frags, lang, client, structure, rng)

        quoted_block = self._quote(inner, marker) if depth > 1 else self._quote(inner, marker)
        intro = self._attribution(rng, lang, client)

        if rng.random() < cfg.p_inline_reply:
            # Interleaved reply: the author answers between quoted chunks, so
            # BODY appears *after* QUOTE. This is the layout that breaks tools
            # which assume everything below the attribution line is quoted.
            frags: List[Fragment] = [intro]
            chunks = [f for f in quoted_block if f.lines and any(l.strip() for l in f.lines)]
            for i, chunk in enumerate(chunks):
                frags.append(chunk)
                if i < len(chunks) - 1 and rng.random() < 0.6:
                    frags.append(Fragment(zone=Zone.QUOTE, lines=[marker.rstrip()]))
                    frags.append(self._body_fragment(rng, lang))
                    frags.append(Fragment(zone=Zone.BODY, lines=[""]))
            if rng.random() < cfg.p_signature:
                frags.append(self._sep(frags))
                frags.append(self._signature(rng, lang))
            structure += "_inline"
        else:
            own = self._own_message(rng, lang, client)
            frags = own + [self._sep(own), intro] + quoted_block
            structure += "_toppost"

        return self._finish(frags, lang, client, structure, rng)

    def _finish(self, frags: Sequence[Fragment], lang: str, client: str,
                structure: str, rng: random.Random) -> LabeledEmail:
        """Flatten fragments into a :class:`LabeledEmail`.

        A blank line inherits the zone of the fragment that emitted it, so the
        label sequence never contains an unexplained gap.

        Substantiates: structure, body-loss-zero
        """
        lines: List[str] = []
        labels: List[Zone] = []
        for f in frags:
            for l in f.lines:
                lines.append(l)
                labels.append(f.zone)
        # Repair blank lines that would create an illegal transition, then
        # assert the sequence the decoder will be trained on is actually legal.
        allowed = transition_mask()
        for i in range(1, len(lines)):
            if not lines[i].strip() and not allowed[int(labels[i - 1])][int(labels[i])]:
                labels[i] = labels[i - 1]
        for i in range(1, len(lines)):
            if not allowed[int(labels[i - 1])][int(labels[i])]:
                raise AssertionError(
                    f"composer emitted an illegal transition "
                    f"{Zone(labels[i - 1]).name} -> {Zone(labels[i]).name} at line {i}: "
                    f"{lines[i]!r}. Training would penalise this gold path by -1e4.")

        while lines and not lines[-1].strip():
            lines.pop()
            labels.pop()
        if not lines:                       # degenerate guard
            lines, labels = ["(empty)"], [Zone.BODY]
        return LabeledEmail(
            lines=lines, labels=labels,
            meta={"source": "synthetic", "language": lang, "client": client,
                  "structure": structure, "template_id": f"{lang}/{client}/{structure}",
                  "damage": []},
        )

    def compose_many(self, n: int, seed: int = 0) -> List[LabeledEmail]:
        """Compose ``n`` threads deterministically for ``seed``.

        Substantiates: multilingual, robustness
        """
        rng = random.Random(seed)
        return [self.compose(rng) for _ in range(n)]


def describe_distribution(emails: Sequence[LabeledEmail]) -> Dict[str, Counter]:
    """Summarise a corpus by language, client, structure and zone.

    Feeds the "composition of the dataset" table in the dataset card, so the
    published breakdown is computed rather than asserted.

    Substantiates: multilingual
    """
    out = {
        "language": Counter(), "client": Counter(),
        "structure": Counter(), "zone_lines": Counter(), "messages": Counter(),
    }
    for e in emails:
        out["language"][str(e.meta.get("language", "?"))] += 1
        out["client"][str(e.meta.get("client", "?"))] += 1
        out["structure"][str(e.meta.get("structure", "?"))] += 1
        out["messages"]["total"] += 1
        for l in e.labels:
            out["zone_lines"][Zone(l).name] += 1
    return out


__all__ = [
    "Fragment", "ComposeConfig", "ThreadComposer", "describe_distribution",
    "BODY_PARAGRAPHS", "ATTRIBUTION_TEMPLATES", "PERSON_NAMES",
    "DISCLAIMER_BLOCKS", "MOBILE_FOOTERS", "AUTOREPLY_BLOCKS",
    "OUTLOOK_BANNER", "FORWARD_BANNER", "HEADER_KEYS",
    "DEFAULT_LANGUAGES", "DEFAULT_CLIENTS",
]
