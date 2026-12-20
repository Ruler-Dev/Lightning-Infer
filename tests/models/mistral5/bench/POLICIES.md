# Risultati sul modello reale, 20 dicembre 2026

**Scelta sperimentale: hybridgate**. Media geometrica dei rapporti +23,2%
sul controllo, +4,0% circa rispetto a MTP sempre attiva. Le differenze
piccole sono sensibili al rumore. Il filtro semplice ha la mediana migliore
sulla modifica del codice. Il runner ordinario non abilita la testa MTP.

| Politica | Codice | Chat | Modifica C++ | Indice |
|---|---:|---:|---:|---:|
| hybridgate | 19.641 | 18.241 | 15.305 | 1.232 |
| gated | 18.133 | 18.010 | 15.606 | 1.202 |
| hybrid | 19.215 | 16.983 | 15.421 | 1.197 |
| calibrated | 17.820 | 17.733 | 15.443 | 1.185 |
| paired | 17.831 | 17.584 | 15.561 | 1.185 |
| recycle | 17.647 | 17.475 | 15.234 | 1.170 |
| savings | 17.938 | 17.002 | 15.395 | 1.170 |
| ucb | 17.385 | 17.782 | 15.037 | 1.166 |
| prompt | 16.440 | 15.997 | 13.638 | 1.070 |
| suffix | 16.482 | 15.925 | 13.645 | 1.069 |
| serial | 14.803 | 15.430 | 12.835 | 1.000 |

Il controllo ha verificato tutti gli ID greedy delle 165 generazioni.
Un audit aggiuntivo per ciascun prompt ha confrontato bit per bit gli
stati finali e i logit dopo rifiuto forzato, accettazione e continuazione.
Per la modifica, questo audit ripassa il prefisso concatenato in prefill
mentre il benchmark ripristina lo stato dopo 96 passi seriali.
La parita degli ID nel benchmark resta un controllo separato. Non sono
state valutate distribuzioni di sampling o sequenze da 256k.

- Codice. hybridgate ha accettato 11/11 proposte, tre dal contesto.
  Il filtro non ha scartato nulla. hybrid segue le stesse scelte.
- Chat. Nessun recupero dal contesto. hybridgate e gated saltano due
  proposte ciascuno e accettano 10/11. La differenza fra i tempi
  di queste due strategie sulla chat non dimostra un vantaggio del recupero.
- Modifica. hybridgate ha accettato 30/32, incluse 15/17 dal contesto.
  gated e MTP semplice hanno accettato 31/32 con le stesse scelte.
- UCB ha sempre selezionato la coppia. Il riciclo non ha trovato nessuna
  proposta scartata riutilizzabile. Le prove sono insufficienti per valutarli
  su conversazioni lunghe. Il tempo mediano di attesa CPU per hybridgate
  e stato 30,09, 30,92 e 45,90 ms per token nei tre casi.
- Il miglior dato non raggiunge 40 tok/s. Con una sola proposta accettata,
  per raggiungerli servono al massimo 50 ms a coppia perfetta.

## Riproduzione

Usare il lock e i controlli del workspace. Il comando eseguito da
F:/infernix-tmp con Git Bash e stato

```bash
bash /c/AI/infernix/mistral5-run/gpu-run.sh policies powershell.exe -NoProfile -ExecutionPolicy Bypass -File F:/infernix-tmp/m5-dec-policies.ps1 0
```

Per ricalcolare i risultati da C:/AI/infernix/mistral5-run eseguire
`py -3.11 compare-policies.py F:/infernix-tmp/m5-paired23.out`.
Il programma verifica esiti, tempi, conteggi e mediane e produce CSV e JSON.

# Dieci strategie di decode greedy per Lightning Infer

## Protocollo

Il confronto usa Mistral 5 Flash 422B, split 36, contesto allocato di 8192,
cache del target FP16, prefisso da 128 righe per passata e piazzamento
fisso degli esperti. La testa MTP rimane residente anche nel controllo.
Ogni variante riparte dallo stesso prefisso, incluse le cache di attenzione,
lo stato GDP e le storie delle convoluzioni. Le proposte usano solo dati
gia disponibili. Il target verifica sempre il token prima di emetterlo.

Per e1 ed e2 si cronometra la generazione dei primi 24 token, incluso
il lavoro sul token finale del prompt. Per e3 il target emette 96 token
iniziali condivisi fra le varianti. Si misurano i 64 successivi per
raggiungere la fase di riscrittura. Il tempo di prefill e il ripristino
iniziale del prefisso sono esclusi. Le tracce JSONL accessorie partono
invece dal primo token su tutti e tre i prompt, per confrontarle con il
ciclo precedente. Il limite di 8192 righe non convalida il caso 256k.

Cinque ripetizioni per variante, ordine ruotato di tre posizioni a ogni
ripetizione. Si riportano la mediana per prompt e la media geometrica dei
rapporti rispetto al seriale per dare lo stesso peso ai tre compiti.
Un pareggio di fatto richiede un confronto esteso. Il tempo di calcolo CPU
e quello di attesa si sovrappongono. La colonna join misura il tempo in cui
il thread di invio attende il risultato CPU mentre la GPU puo lavorare.

## Algoritmi e fonti

Sono adattamenti locali dei principi descritti nei paper. Ogni verifica
eseguita nel confronto completo tratta al massimo due righe. Le catene
piu profonde, il prefetch e il piazzamento dinamico sono studi separati.

1. **paired** usa il predittore MTP del modello per ogni coppia. Il target
   conferma la proposta se coincide con il suo argmax. Si veda
   [Leviathan et al.](https://arxiv.org/abs/2211.17192).
2. **gated** accetta il costo della verifica se il divario fra i due logit
   migliori della testa raggiunge 1. Ispirato al controllo dinamico di
   [DISCO](https://arxiv.org/abs/2405.04304), con soglia locale senza training.
3. **hybrid** preferisce la continuazione di un suffisso di almeno quattro
   token nel contesto e altrimenti usa MTP. Il predittore aggiorna comunque
   la propria cache. Combina [LLMA](https://arxiv.org/abs/2304.04487) e MTP.
4. **prompt** cerca nel solo input immutabile il suffisso piu lungo fra
   3 e 32 token, con preferenza per la ricorrenza piu recente. In assenza
   di corrispondenze esegue un passo seriale. Ispirato a LLMA.
5. **suffix** usa un indice incrementale sul prompt e sulla risposta.
   Considera le ultime otto ricorrenze del bigramma finale e richiede
   almeno quattro token in comune. Deriva dal principio di
   [SuffixDecoding](https://arxiv.org/abs/2411.04975).
6. **ucb** seleziona MTP o seriale con un indice ottimistico del tasso di
   successo. I tempi di riferimento sono quelli del ciclo paired21.
   Ispirato a [BanditSpec](https://arxiv.org/abs/2505.15141).
7. **savings** misura i millisecondi risparmiati sulle ultime 32 coppie.
   Dopo quattro prove puo sospendere MTP, riprovando dopo sette passi
   seriali. Si vedano [Cascade](https://arxiv.org/abs/2506.20675)
   ed [EVICT](https://arxiv.org/abs/2605.00342).
8. **recycle** conserva il successore calcolato dal target sul ramo scartato.
   Lo ripropone una volta se quel token ricompare. Il target lo riverifica
   nella posizione corrente. Variante lineare di
   [Token Recycling](https://arxiv.org/abs/2408.08696).
9. **calibrated** stima il successo in quattro fasce di margine. Osserva
   anche la correttezza delle proposte saltate dal confronto con il passo
   seriale. Dopo due osservazioni per fascia confronta il valore atteso con
   i tempi profilati, seguendo il principio di
   [Sequoia](https://arxiv.org/abs/2402.12374).
10. **hybridgate** usa la continuazione del contesto se presente e applica
    il filtro di margine alla sola proposta MTP in assenza di una copia.
    Combina i principi di SuffixDecoding e DISCO.

Le strategie che non trovano corrispondenze possono seguire esattamente lo
stesso percorso del controllo o di MTP. In questi casi una differenza di
tempo da sola non prova un vantaggio del metodo.

## Replica indipendente e nuovo criterio

La replica m5-paired24 ha completato le 165 generazioni con gli stessi ID
del controllo e tre verifiche di stato. Hybridgate ha dato 19.523, 18.760
e 14.574 tok/s (rapporto geometrico 1.222). Queste prove brevi servono
solo per la regressione. Per la velocita usare jobqueue-long.json.
