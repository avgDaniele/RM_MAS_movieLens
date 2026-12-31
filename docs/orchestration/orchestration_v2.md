# Mappa di implementazione del protocollo

Questa nota collega il report revisionato e le sezioni 04.1 e 04.2 della tesi al codice. Le scelte operative introdotte per rendere il sistema eseguibile sono raccolte in fondo. Il [percorso pratico](../../GUIDA_ORCHESTRAZIONE.md) copre installazione, demo, pilot, ripresa e valutazione.

## Integrazione con il progetto

Il protocollo v3 identifica anche i sorgenti storici di `movie_rag`. I nuovi moduli vivono in `src/movie_orchestration` per preservare il lavoro già svolto. Riutilizzano configurazione dei provider, gateway e servizio MCP, tipi delle risorse, adattatore MovieLens, encoder, gestione Qdrant, manifest, vettori v3 ed evaluator dei rating. La logica di coordinamento è nuova. I notebook e i flussi storici rimangono eseguibili separatamente. Le campagne v2 salvano snapshot propri.

## Flussi e budget iniziali

| Flusso | Chiarimenti | Ricerche totali | Nuova ricerca diretta | Decisione dopo una ricerca |
| --- | ---: | ---: | --- | --- |
| A | 0 | 1 | No | Dopo la validazione passa ad Answer |
| B | 2 | 3 | No | Può chiedere un chiarimento. La risposta riattiva Elicitation |
| C | 0 | 3 | Sì | Può eseguire la ricerca proposta dal Validator |
| D | 2 | 3 | Sì | L’Orchestrator decide l’azione e i parametri, anche diversi dalle proposte |
| E | 2 | 3 | Sì | Il controller sceglie in ordine di priorità dalle proposte del Validator |

La prima ricerca e ogni ricerca successiva a una risposta consumano lo stesso budget delle ricerche dirette. `retrieve_allowed` governa solo queste ultime. In B, con due risposte, sono quindi possibili tre ricerche. Ogni domanda consuma un chiarimento, qualunque sia il proponente. Per poter domandare deve rimanere anche una ricerca. Il controller persiste `WAITING_USER` e non genera da sé la risposta. Dopo la risposta ritorna a Elicitation, che aggiorna l’intento e può proporre un’altra domanda, nei limiti del budget.

In A, B, C ed E la diagnosi `SUFFICIENT` chiude la ricerca. Altrimenti la politica privilegia la domanda nuova, poi una ricerca nuova, quando previste e disponibili. La ragione `BUDGET_EXHAUSTED` richiede una proposta ammissibile per il flusso bloccata dal limite. Se non ci sono proposte utilizzabili la ragione è `NO_CORRECTIVE_ACTION`. Terminare sull’ultima ricerca utile con esito sufficiente dà `OBJECTIVE_REACHED`.

In D il controller passa le azioni legali all’Orchestrator e ne controlla l’output. L’Orchestrator può discordare dal Validator. `STRATEGIC_FINISH` è ammesso solo se esiste un’alternativa. Ogni `FINISH` valido porta ad Answer. La diagnosi, la ragione di arresto e la qualità dichiarata della risposta rimangono tre valori distinti.

## Corrispondenza dello stato

Lo snapshot JSON è un `Run`. La parte operativa è `run.state`, di tipo `WorkflowState` in [contracts.py](../../src/movie_orchestration/contracts.py). Ogni agente riceve una proiezione esplicita, costruita da `context_for` in [agents.py](../../src/movie_orchestration/agents.py).

| Concetto del report | Campo in `run.state` | Interpretazione |
| --- | --- | --- |
| Intento complessivo | `intent` | Esigenze note, query semantica complessiva, vincoli e ambiguità |
| Ultima query | `last_query` | Ultima richiesta effettivamente inoltrata, con filtri locali |
| Conversazione | `conversation` | Richiesta, domande, risposte e provenienza |
| Storico query | `searches` | Query, attore, risposta MCP con ordine e punteggi, ID ammissibili e nuovi |
| Candidati cumulativi | `candidates` | Una scheda per ID, con numeri delle ricerche che lo hanno restituito |
| Storico validazioni | `validations` | Diagnosi, proposte e riferimenti dopo ogni ricerca valida |
| Storico decisioni | `decisions` | Attore, scelta, alternative ammesse, parametri e motivazione |
| Cronologia effettiva | `transitions` | Eventi numerati, tempi UTC, budget residuo e dettagli |
| Budget | `budget` | `budget_clarify`, `budget_retrieve` e `retrieve_allowed` |
| Stato corrente | `workflow_status` | RUNNING, WAITING_USER, COMPLETED o FAILED |
| Stato finale | `final_status` | SUCCESS, PARTIAL, INSUFFICIENT o ERROR |
| Motivo dell’arresto | `termination_reason` | OBJECTIVE_REACHED, BUDGET_EXHAUSTED, NO_CORRECTIVE_ACTION, STRATEGIC_FINISH o TECHNICAL_ERROR |
| Raccomandazione | `final_answer` | Lista ordinata, spiegazioni, limiti, motivazione, stato e testo |
| Storico aggiunto | `elicitations` | Ricostruzione delle successive interpretazioni dell’intento |

`run.calls` distingue tentativi fisici da operazioni logiche. Contiene input, output grezzo quando disponibile, tempi, tracce, errori ed eventuali consumi. `configuration` congela prompt risolti, profili privi di chiavi, impostazioni, versioni e identificativi del backend. `rankings` conserva liste ordinate di ID. `case` e `disclosures` appartengono alla valutazione privata. I modelli non ricevono schede obiettivo, rating, ID dei requisiti, profilo sorgente o etichette A–E. Il controller applica le esclusioni di 1A/1B al tool.

## Contratti

| Componente | Dati visibili | Risultato e controlli |
| --- | --- | --- |
| Elicitation | Conversazione, intento precedente e storico delle ricerche | Intento aggiornato e query eseguibile, domanda opzionale, motivazione. Schemi e tipi dei filtri verificati |
| MCP | Query semantica, filtri, esclusioni tecniche, limite | ID unici ordinati, titoli, testi, metadati e punteggi. Controlli su conteggi, posizioni, risposta ed esclusioni |
| Validator | Intento, candidati cumulati, ultima ricerca e quantità richiesta | SUFFICIENT, PARTIAL o INSUFFICIENT, diagnosi motivata e proposte opzionali. ID citati verificati. Pool cumulativo vuoto implica INSUFFICIENT |
| Orchestrator | Intento, conversazione, candidati, ricerche, validazioni, decisioni, operazioni, budget, azioni consentite | Una sola azione. Domanda per CLARIFY, query per RETRIEVE, motivo per FINISH. Controllo dell’ammissibilità |
| Answer | Intento, candidati cumulati, ultima diagnosi, arresto, quantità richiesta | ID unici appartenenti ai candidati entro il limite richiesto. Lista vuota ammessa solo con INSUFFICIENT |
| Controller | Stato, configurazione, output strutturati | Convalida contratti, avanza o sospende, aggiorna budget, registra errori e tracce |

Un ID estraneo nella lista di Answer invalida l’intera risposta. Il controller conserva il tentativo e l’output grezzo, registra `CONTRACT_ERROR` e conclude con `FAILED / ERROR / TECHNICAL_ERROR`. Nessuna correzione silenziosa e nessun nuovo tentativo LLM. L’eventuale ranking di retrieval già prodotto resta disponibile a fini diagnostici. La risposta libera potrebbe comunque menzionare un titolo improprio non presente negli ID. Per controllare il testo serve una verifica qualitativa.

Un errore infrastrutturale transitorio può comportare un solo nuovo tentativo con gli stessi argomenti. Il tentativo aggiuntivo pesa sul costo ed è escluso dal consumo strategico. Una ricerca valida vuota prosegue con il Validator. `INSUFFICIENT` può essere un esito valido di una sessione completata.

## Valutazione separata dal sistema

| Oggetto | Convenzione implementata |
| --- | --- |
| Pertinenza semantica | Media dei voti semantici per film divisa per 2, poi media sui film restituiti |
| Copertura | Media dei massimi per requisito divisa per 2. Categorie LIST separate |
| ITEM-CVR | Quota di film con almeno uno zero certo. Il gruppo LIST contribuisce un singolo OR inclusivo |
| Tasso di violazione dei requisiti | Zeri certi sulle coppie film e requisito individualmente applicabile, stesso raggruppamento |
| LIST-CVR | Quota di categorie LIST senza alcun film con voto almeno 1 |
| Giudizio globale | R.G indipendente sull’intento completo. Media normalizzata, Precision@K e nDCG@K rispetto al pool comune |
| Processo | Chiamate fisiche per ruolo e MCP, tentativi, ricerche logiche, domande, token, tempi, candidati unici, novità e ridondanza |
| Acquisizione di informazioni | Quota dei requisiti mancanti all’inizio e poi dichiarati dall’operatore. Non definita senza requisiti mancanti |
| Tassi | Completamento ed errore sui terminali. Risultato vuoto, insufficienza ed esaurimento budget sui completati. Si riportano entrambi i conteggi |

Le misure per requisito sono calcolate sia su tutti i requisiti sia su quelli effettivamente comunicati. Un errore di estrazione dell’agente non cancella un requisito dal secondo insieme. I giudizi semantici sono graduati 0, 1, 2. I predicati strutturati vengono ricalcolati separatamente sui metadati con esito 0 o 2. Una cella non compilata blocca lo scoring. `UNKNOWN` è un giudizio esplicito di non determinabilità. I conteggi degli ignoti accompagnano i tassi di violazione certa. Nella vista comunicata si considerano solo le categorie già espresse, anche quando ne rimane una sola. Una coproduzione può coprire più categorie contemporaneamente. Una media o un massimo incerti restano mancanti. Un massimo di 2 e la presenza di almeno un voto positivo per LIST sono già conclusivi. I token mancanti sono distinti dai consumi pari a zero.

Nel pooling un film è valutato una volta per intento anche se compare in più flussi, varianti o repliche. Il guadagno nDCG è `2^voto − 1`. La soglia di Precision è 1, il denominatore è K. Un pool con giudizi globali ignoti impedisce di determinare l’ideale. In caso di risposta vuota valida, copertura e precisione valgono zero, le medie e le misure individuali non sono definite, LIST-CVR vale 1 se applicabile. nDCG vale zero con ideale positivo ed è assente con denominatore zero. Un errore tecnico rimane separato da questi casi.

Confrontare D ed E a parità di intento e variante. La differenza esportata è D meno E. Esaminare separatamente full e partial e indicare quante coppie hanno entrambi gli esiti definiti. Le repliche aggiuntive consentono di studiare la variabilità, senza aumentare il numero di intenti indipendenti. Per la seconda annotazione, `agreement_card` misura accordo esatto e distribuzione degli scarti sulle coppie valutabili. La correttezza semantica delle traiettorie richiede una verifica qualitativa.

## Scelte operative da registrare o confermare nel pilot

1. **Due uscite per k = 0.** La pipeline A usa una ricerca, Validator e Answer, con limite 10 per entrambi i ranking. Proposta da congelare prima del test — usare Final per la prestazione del sistema completo e Retrieval per isolare il contributo della selezione. Il codice non impone questa scelta. La generazione delle richieste e i due ranking di baseline entrano dall’esterno.
2. **Ampiezza della ricerca.** Per l’ablation si recuperano fino a 10 risorse per chiamata e se ne consigliano fino a 5. Il catalogo è quello descrittivo v3 con vettori delle risorse già calcolati. Per i filtri si usa l’adattatore del progetto. `countries` unisce origine e produzione, `language` indica la lingua originale, `genres` unisce i generi MovieLens e TMDb. Verificare su esempi reali il significato di nazionalità e i codici presenti. Gli estremi di anno e durata sono inclusivi.
3. **Domande e ripetizioni.** Elicitation fornisce sempre una query di riserva. La presenza di una proposta rappresenta il giudizio di utilità dell’agente. La politica automatica scarta domande e ricerche correttive identiche dopo normalizzazione di maiuscole, spazi e ordine dei valori. Due paraprasi possono ancora essere distinte. D può ripetere una ricerca a proprio costo.
4. **Costo di D.** L’Orchestrator è chiamato dopo ogni validazione anche se rimane solo FINISH, per attribuire il motivo d’arresto. Questa chiamata conta nelle metriche. Verificare nel pilot se mantenere la convenzione. D ed E condividono componenti, configurazione e budget operativi.
5. **Errore e ripresa.** La traccia si aggiorna durante l’esecuzione. Si può riprendere una sessione in attesa con la stessa configurazione. Prima di archiviare il pilot controllare se le violazioni dipendono da prompt, limiti di output o incompatibilità del modello. Ogni variazione richiede una nuova cartella di campagna. Conservare il manifest del pilot accettato e confrontarlo con la configurazione usata nel test.
6. **Tempi e costi.** Il tempo umano fra domanda e risposta è escluso. Le scritture degli snapshot e l’eventuale primo caricamento dell’encoder possono incidere sul tempo osservato. Dichiarare se l’encoder è stato preriscaldato. I costi sono misurati in chiamate, token e tempo. Nessuna tariffa monetaria è presunta.

