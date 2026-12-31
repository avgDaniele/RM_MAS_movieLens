# Orchestrazione A–E e cold-start testuale

Implementazione sperimentale v2 per il progetto **RM_MAS_movieLens**. Il punto d’ingresso consigliato è [il notebook di debug](notebooks/orchestration_v2_debug.ipynb). Per confrontare codice e tesi consulta la [mappa di stato, contratti e scelte metodologiche](docs/orchestration/orchestration_v2.md).

## Prima prova in locale

Se hai scaricato il pacchetto con le sole aggiunte, estrailo nella cartella che contiene `pyproject.toml`. Mantieni i tuoi dataset, le cache, i notebook e il file `.env`. La copia completa include le nuove aggiunte e i file del progetto ricevuto, esclusa la cronologia Git. I comandi partono dalla radice del progetto. Usa l’ambiente Python del progetto, preferibilmente 3.12.

```bash
python -m pip install -e .
python -m movie_orchestration run D "Cerco film su memoria e identità"
python -m movie_orchestration prompt validator
```

Senza `--live` i provider e la ricerca sono simulati. La demo riproduce transizioni specifiche e ignora la semantica della domanda. Non usarne gli output come risultati. In una demo standard B ed E chiedono un chiarimento. D sceglie una ricerca alternativa rispetto alla proposta del Validator. Per riprendere una sessione, sostituisci `ID` con l’identificativo stampato.

```bash
python -m movie_orchestration --live run B "Cerco un film sulla memoria"
python -m movie_orchestration --live reply ID "Mi interessa il rapporto con l'identità"
python -m movie_orchestration show ID --raw
```

Le opzioni globali `--live`, `--config` e `--directory` precedono il comando. Usa la stessa directory e modalità quando rispondi a una domanda. Per `show` basta la directory. I percorsi automatici per prove libere sono `outputs/ae_demo` e `outputs/ae_live`.

## Configurazione e debugging

| Dove intervenire | Cosa contiene |
| --- | --- |
| [orchestration_v2.json](configs/orchestration_v2.json) | Un profilo e un prompt per ruolo, budget, cutoff, timeout MCP e retry |
| [llm_profiles_v2.json](configs/llm_profiles_v2.json) | Modelli, temperatura, token massimi di output, timeout e nomi delle variabili per le chiavi |
| [Prompt](configs/orchestration_prompts/) | Istruzioni di Elicitation, Validator, Orchestrator e Answer in file distinti |
| [agents.py](src/movie_orchestration/agents.py) | Assemblaggio del prompt effettivo, contesto visibile a ciascun ruolo e provider |
| [contracts.py](src/movie_orchestration/contracts.py) | Schemi Pydantic, stato operativo, eventi e metadati privati |
| [controller.py](src/movie_orchestration/controller.py) e [policy.py](src/movie_orchestration/policy.py) | Transizioni, check, budget e priorità di E |
| [experiments.py](src/movie_orchestration/experiments.py) | Schede, piano, repliche, manifest e ripresa |
| [metrics.py](src/movie_orchestration/metrics.py) e [pooling.py](src/movie_orchestration/pooling.py) | Valutazione separata dal sistema, incluse le due uscite per k = 0 |

Il comando `prompt` accetta `elicitation`, `validator`, `orchestrator` o `answer`. Mostra il profilo e il testo completo, incluso lo schema JSON. Per una variante del pilot copia il file di configurazione nella stessa cartella, seleziona per ciascun ruolo il profilo desiderato e usa `--config configs/mio_pilot.json`. I percorsi interni sono relativi al file JSON. D ed E devono usare la stessa configurazione.

Ogni sessione ha un JSON dedicato. Per ricostruire una chiamata apri `calls[i].arguments`, `calls[i].raw`, `calls[i].trace` e `configuration.roles[ruolo].system_prompt`. Gli output grezzi restano disponibili anche se lo schema è errato. Gli ID strutturati sono la fonte per il ranking. Il testo libero richiede una verifica qualitativa distinta.

## Aggiornamento GTE per chi ha già installato la v2

Applica i file dalla radice del progetto. Se hai modificato prompt o profili, conservali.
Se hai personalizzato il JSON dell’orchestrazione, aggiungi soltanto questa proprietà alle tue copie, compresi i file passati a `--config`.

```json
"embedding_revision": "9bbca17d9273fd0d03d5725c7a4b0f6b45142062"
```

La revisione indicata è quella scelta per la prova. Il manifest v3 da solo non certifica che sia stata usata per generare il catalogo. Ripristina eventuali modifiche precedenti a `src/movie_rag` che hanno alterato il fingerprint, mantenendo il manifest originale. Riavvia il kernel senza eseguire la vecchia patch.

CLI e notebook usano la stessa sessione live. Prima di chiamare i provider la sessione carica il modello dal percorso locale con `local_files_only=True` e verifica la dimensione. La demo non carica GTE. Il percorso predefinito è `~/.cache/huggingface/hub/models--Alibaba-NLP--gte-multilingual-base/snapshots/<embedding_revision>`. Per una cache personalizzata imposta `HF_HUB_CACHE` alla directory che contiene la cartella `models--...`. Se mancano i pesi o le dipendenze del modello, verifica la cache indicata nell’errore.

Per controllare protocollo e caricamento locale senza invocare gli LLM, usa dalla radice del progetto con la configurazione predefinita

```bash
python -c 'from movie_orchestration.runtime import from_v3; enc = from_v3()[2]; enc.load(); print(enc.snapshot, enc.dimension); enc.unload()'
```

La traccia live registra `configuration.backend.embedding_revision` e `embedding_source`. Il codice aggiornato cambia il digest dell’orchestrazione. Avvia una nuova campagna in una directory distinta e mantieni le tracce precedenti separate.

## Pilot reale

```bash
python -m pip install -r requirements-orchestration.txt
python -m movie_orchestration --live run A "Cerco film italiani usciti dopo il 2000 sulla memoria"
```

Il comando live può consumare credito. Il modello predefinito è quello del profilo `gemini_free` già presente nel progetto. Controlla che il modello del profilo sia disponibile nel tuo account. Per OpenAI seleziona `openai_default` o un tuo profilo. Le chiavi sono caricate dall’ambiente o da `.env` nella radice. I modelli utilizzano il JSON restituito dal provider, validato localmente senza correzioni automatiche.

La modalità live usa `Protocol.load` e `load_vectors` del benchmark v3. Richiede il CSV arricchito, il CSV MovieLens e il protocollo originale con manifest, file verificati e cache `artifacts/embeddings` sotto `datasets/processed/recommendation_protocol/rs_coldstart_v3`. Queste risorse non sono nello ZIP fornito. Usa la tua copia di lavoro che le contiene. Una mancata corrispondenza dei file con il manifest interrompe la preparazione. Non viene rigenerato alcun artefatto v3.

Il server MCP del progetto usa una collezione Qdrant temporanea in memoria. Riutilizza i vettori v3, arricchisce i payload con i metadati filtrabili e non scrive nelle collezioni storiche. Una sessione Python riusa l’indice per tutte le richieste. Se usi più comandi separati, l’indice viene ricostruito a ogni avvio live.

```python
from movie_orchestration import session

async with session(live=True, directory="outputs/prove_pilot") as app:
    run = await app.start("Vorrei film sull’identità", "D")
    while run.question:
        print(run.question)
        run = await app.reply(run.run_id, input("Risposta > "))
    print(run.state.final_status, run.state.termination_reason, run.rankings, run.error)
```

Le chiamate `await` sono adatte a un notebook. In uno script racchiudile in una funzione asincrona eseguita con `asyncio.run`. Il tempo di attesa umana è escluso da `processing_ms`. La prima ricerca può includere il caricamento del modello. Riusa la sessione e documenta il riscaldamento quando confronti le latenze.

## Ablation study

La [scheda di esempio](configs/orchestration_example.json) descrive un solo intento sintetico. Le alternative strutturate usano i predicati dei filtri MovieLens. Un requisito senza `alternatives` richiede una valutazione umana. Un requisito semantico in OR, come «guerra oppure povertà», riceve un unico voto. Segna tutte le categorie del solo gruppo LIST con `scope="LIST"`. La chiave `partial_ids` identifica i requisiti già comunicati al sistema nella versione parziale.

```bash
python -m movie_orchestration --directory outputs/demo_campagna ablation configs/orchestration_example.json --interactive
python -m movie_orchestration --directory outputs/demo_campagna summary outputs/demo_costi
python -m movie_orchestration --directory outputs/demo_campagna pool configs/orchestration_example.json outputs/demo_voti
```

Durante l’interazione rispondi solo a ciò che viene chiesto. Inserisci gli ID dei requisiti effettivamente comunicati separati da spazi. Se non riveli nuove informazioni, premi invio nel campo ID. Senza `--interactive`, il controller lascia in attesa chi ha domande e passa all’esecuzione successiva. Ripeti lo stesso comando con `--interactive` per completare le pause. In alternativa usa `reply ID "testo" --ids R1 R4`.

Per le prove reali aggiungi `--live` e usa directory distinte per pilot e test. Seleziona `--split pilot` o `--split test`. Con 4 schede il pilot produce 40 esecuzioni. Con 12 schede di test, di cui 4 marcate `"repeat_de": true`, si ottengono 120 sessioni di base e 32 aggiuntive. Il piano non impone queste numerosità al debug. Seleziona esplicitamente le schede per le repliche prima di avviare il test.

Il file `plan/manifest.json` salva il piano e la configurazione risolta. Cambiamenti successivi impediscono la ripresa nella stessa cartella. Per il passaggio da pilot a test confronta le impronte delle configurazioni e mantieni separati gli intenti. Una campagna può essere spezzata con `--max-new 2`, che limita le nuove sessioni, non il numero di chiamate interne. I risultati terminali non vengono rieseguiti. La CLI si ferma al primo errore salvo `--continue-after-error`. Questo flag consente di passare alle sessioni successive, senza ritentare la sessione fallita.

### Annotazione e confronto

Apri i CSV di `outputs/demo_voti` con separatore virgola e codifica UTF-8. Il pool unisce gli output finali per intento, inclusi varianti e repliche. Non mostra posizione, flusso, diagnosi o spiegazioni. Mantieni le colonne di identità e i voti automatici. Compila le celle semantiche e `R.G` con 0, 1, 2 o `UNKNOWN`. Per la seconda persona genera un’altra copia cieca prima di compilare la prima. Conserva entrambe le versioni indipendenti. La riconciliazione dei disaccordi e la scelta del sottoinsieme restano all’operatore.

Per confrontare i due annotatori prima di riconciliare i voti, il secondo CSV può contenere solo le righe preselezionate. La funzione seguente calcola per requisito semantico e R.G la quota di accordo esatto sulle coppie giudicabili, le frequenze degli scarti assoluti 0, 1 e 2, lo scarto medio e il numero di coppie con giudizi mancanti. I voti automatici restano esclusi.

```python
from movie_orchestration import runs
from movie_orchestration.experiments import read_cards
from movie_orchestration.pooling import agreement_card
card = read_cards("configs/orchestration_example.json")[0]
accordo = agreement_card("outputs/demo_voti/intent_001.csv", "secondo/intent_001.csv",
                         card, runs("outputs/demo_campagna"))
```

```bash
python -m movie_orchestration --directory outputs/demo_campagna score configs/orchestration_example.json outputs/demo_voti outputs/demo_risultati
```

`runs.csv` e `runs.jsonl` contengono le misure per esecuzione. `rates.csv` separa i tassi per flusso, variante e ripetizione. I CSV `paired_*.csv` riportano D meno E per intento e variante sulla prima esecuzione. Usa `paired_de(frame, metrica, include_repeats=True)` per aggregare le repliche prima della differenza. Le cartelle di export devono essere nuove per evitare sovrascritture.

## k = 0

Il comando riceve richieste già generate o spontanee. La conversione è esplicita, senza rigenerare il profilo. Nel [JSONL di esempio](configs/k0_example.jsonl) una riga contiene `scenario_id`, `text` e i dieci `source_ids`. Per 1C ometti gli ID sorgente, mantieni il testo originale e usa uno `scenario_id` univoco per richiesta, con `participant_id` pseudonimo e `category`. Per 1A e 1B, in live l’identità e lo split delle sorgenti vengono verificati sui dieci ID visibili a k = 10 prima della prima chiamata. Il pilot usa casi del validation set.

```bash
python -m movie_orchestration --directory outputs/demo_k0 k0 configs/k0_example.jsonl --study 1A --split pilot
```

Per i dati reali usa `--live`, il tuo JSONL, una directory dedicata e lo split corrispondente. Conserva il testo naturale proveniente dalle stesse informazioni positive e negative usate da GTE Direct. Il comando esegue unicamente la pipeline. La generazione delle query, Most Popular e GTE Direct restano esterni. Se 1B è un sottoinsieme di 1A, riusa direttamente gli oggetti `Run` di 1A.

```python
from movie_orchestration import load_run
from movie_orchestration.metrics import k0_ratings
from movie_orchestration.pooling import k0_pool, write_csv, score_k0
from movie_rag.recommendation_benchmark import BenchmarkConfig, Protocol

# Nell'ambiente del progetto, una volta congelati i ranking.
protocol = Protocol.load(BenchmarkConfig.load("."))
run = load_run("outputs/k0_validation", id_esecuzione)
print(run.rankings["llm_pipeline_retrieval"], run.rankings["llm_pipeline_final"])
metriche_1a = k0_ratings(run, **protocol.private_truth(), catalog_ids=protocol.ids)
# Per includere gli altri due sistemi passa anche baselines=baseline.
```

Per 1B e 1C prepara `baseline = {"most_popular": [...], "gte_direct": [...]}` con gli ID ordinati, già esclusi gli eventuali sorgenti. `catalog` è una mappa da ID stringa a `ResourceDocument` con titolo, testo e metadati omogenei. Puoi ottenerla con `catalog = {str(d.resource_id): d for d in catalog_resources(frame)}`, dove `frame` è il CSV arricchito ristretto al catalogo comune e `catalog_resources` proviene da `movie_orchestration.runtime`.

```python
rows, rankings = k0_pool(run, baseline, catalog)
write_csv("voti_utente.csv", rows)
# Compilare relevance e, in 1C, interest (0, 1, 2), seen e sufficient_info (YES, NO o UNKNOWN).
metriche = score_k0("voti_utente.csv", run, baseline, catalog)
```

La pipeline conserva entrambe le uscite. Prima del test esplicita nel protocollo quale usi per il risultato principale. La funzione 1A rifiuta sovrapposizioni fra profilo e target. Lo schema A usa i 20 rating privati, B aggiunge l’holdout ulteriore.

## Test e dati da proteggere

```bash
python -m pytest -q tests/test_orchestration*
MOVIE_RAG_LLM_CONFIG="$PWD/configs/llm_profiles_v2.json" python -m pytest -q
```

I test di orchestrazione sono 49. Il modello GTE è simulato nei test. I test degli SDK usano HTTP simulato. Il percorso v3 usa file sintetici, vettori di prova, MCP e Qdrant reali. Installa le dipendenze opzionali per eseguire anche i test di integrazione. Il profilo storico v1 omette `supports_temperature=false` per OpenAI e fallisce già nell’archivio di partenza il relativo test. Il profilo v2 esplicito rispetta questo contratto.

Le tracce contengono conversazioni, testi, proposte e risposte grezze. Tienile fuori da Git e distribuisci agli annotatori solo i CSV pertinenti. Ogni sessione usa scritture atomiche e un lock. Dopo un arresto anomalo verifica che il processo sia terminato prima di intervenire sul lock. Il ripristino automatico è previsto per `WAITING_USER`. Una sessione interrotta in `RUNNING` richiede verifica manuale per evitare chiamate duplicate.

