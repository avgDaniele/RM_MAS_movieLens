# Recommendation 06 · K = 0 testuale

## Avvio

Estrai lo ZIP nella radice di RM_MAS_movieLens, dove si trovano già `configs/`, `notebooks/` e `src/`. Le cartelle si uniscono senza sostituire i file di v3. Usa il kernel Python del progetto, con le dipendenze LLM del provider scelto, Jupyter e python-dotenv. Il registro è `configs/llm_profiles_v2.json`. Verifica nel primo output che il modello del profilo sia disponibile sul tuo account. Per cambiare provider indica un ID già presente nel registro in `PROFILO_LLM`. Conserva la chiave nel tuo ambiente locale.

Apri `notebooks/recommendation_06_k0_query_construction.ipynb`. Il modulo di supporto è nella stessa cartella, come nel notebook 05. Non cambia l’impronta delle sorgenti di v3.

| Azione | FASE | APPROVAZIONE | Massimo di nuove invocazioni logiche |
|---|---|---|---:|
| Ispeziona esempi e sorgenti | `None` | `None` | 0 |
| Genera la coppia reale | `"preview"` | `None` | 2 |
| Completa i 30 casi di validazione | `"validation"` | SHA-256 dell’anteprima esaminata | 28 |
| Genera il test | `"test"` | SHA-256 della validazione esaminata | 150 |

Il notebook mostra l’impronta al termine della revisione. Copiala come stringa tra virgolette. Dopo una modifica al modulo riavvia il kernel. Esegui una fase per volta. In caso di timeout rimangono i record completati. Il limite è per esecuzione e non comprende eventuali retry interni del provider. Non avviare due copie in parallelo.

## Materiale necessario

Tutti i percorsi sono relativi alla radice della repository.

- `datasets/processed/recommendation_protocol/rs_coldstart_v3/protocol_manifest.json`
- `datasets/processed/recommendation_protocol/rs_coldstart_v3/inputs/scenarios.csv`
- `datasets/processed/recommendation_protocol/rs_coldstart_v3/inputs/visible_interactions.csv`
- `datasets/processed/dataset_enriched_movielens_tmdb_full.csv`

Il modulo verifica l’impronta della configurazione e dei tre CSV rispetto al manifest. Si appoggia alla validazione originaria dello split. Non apre la verità di riferimento, non la ricostruisce e non la verifica di nuovo. La separazione dei target va controllata anche nel futuro valutatore. Non servono Qdrant, MCP o un encoder per generare il testo.

## Criteri del pilot

La parte deterministica usa generi e keyword TMDb. Il peso di un voto alto è il voto meno 3,5. Per i voti bassi è 2,5 meno il voto. I neutrali non partecipano alla sintesi. La differenza fra quote pesate evita di usare una stessa caratteristica per entrambi i poli. Numero di termini, minimo di supporto, sottrazione della quota opposta e lista dei tag esclusi sono proposte da valutare. In particolare un unico film negativo può azzerare la quota di un genere apprezzato. Usare `scheda(i, dettaglio=True)` per esaminare anche i termini scartati.

L’LLM vede le sinossi e i metadati dei film polarizzati con riferimenti locali. Niente campi utente, tag o statistiche MovieLens. Giudicare a mano se i riferimenti supportano davvero il tema, se la formulazione è troppo specifica o generica e se la penalità su un intero genere è plausibile. Gli esempi offline usano estratti dai due notebook di arricchimento forniti, voti inventati e sintesi illustrative. Non costituiscono osservazioni del modello configurato.

## Artefatti per GTE e pipeline

In `datasets/processed/recommendation_queries/k0_v1/<impronta>/` si trovano la ricetta con prompt e configurazione del provider, un record immutabile per scenario con evidenze, sintesi e trace, e un JSON per ciascuna fase completata. Le chiavi API non sono salvate. Gli errori sono registrati in `errors.jsonl`. Il codice non scrive nella directory del protocollo v3.

- `rows` contiene una riga per scenario. `query_id` identifica la stessa query fra la preview e la validation. Per 1A usare l’export della fase, senza aggiungervi la preview. Per 1B filtrare `pool_1B`.
- `model_inputs(row)` fornisce la coppia positiva/negativa per GTE, il testo per la pipeline e il set di ID esclusi. Tenere tali ID nel runner, fuori dal prompt. Le clausole sono le stesse, mentre la rappresentazione differisce. Non dare all’LLM della pipeline i voti, i campi diagnostici o i riferimenti di supporto.
- Il futuro benchmark deve escludere i dieci film per tutti i sistemi. Il precedente evaluatore B a livello zero **reintroduce i dieci film sorgente**. Per 1A utilizzare i target di `source_k=10`, mantenendo `k=0` come etichetta sperimentale. Non passare l’export direttamente al vecchio runner.
- Con soli negativi o soli neutri decidere il ripiego durante la validazione e conservare la tipologia di segnale nelle analisi. Con sintesi irrisolte non sostituire a mano le query di test. Registrare e rendicontare i casi.
- Questa fase termina prima dello scoring. Il valore della penalità GTE e il confronto tra i ranking restano esterni. Le due uscite della pipeline condivideranno una sola esecuzione per query.

## Verifica offline

Dalla radice del progetto esegui `python -m pytest -q tests/test_recommendation_06_k0.py`. I test simulano un provider e costruiscono file temporanei pubblici senza directory di valutazione privata.
