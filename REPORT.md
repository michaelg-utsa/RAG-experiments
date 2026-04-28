# Michael Goolsbey | vkr444 | 04/27/2026
## CS 6263-901 | Assignment IV Report | Track A

Note on the vector store: The assignment lists chroma as the default vector store. While I initially implemented it with chromadb, on my windows machine, it kept crashing due to an access violation 0xC0000005 regardless of the version combinations I used. Because of this, I instead replaced the vector store with a small pure numpy persistent collection. In a larger project, as I understand this would not be an efficient way to do this. However for the purposes of this project, it worked fine for a 5,000 passage corpus. The rest of the pipeline is unchanged.

### I. Pipeline Summary

The pipeline builds a retrieval-augmented generation system using a starter corpus of 5,000 simple english wikipedia articles + 5 added articles (with the chosen topic of English monarchy).

ingest.py loads the simple english wikipedia dataset from huggingface, takes the train split, cleans up each article, skips too short articles, cuts off long articles, embeds the selected passages with sentence-transformers/all-MiniLM-L6-v, and saves everything into a local NumPy-based collection.

run_part1.py runs the first set of queries against this collection.

run_part2.py loads the 5 custom txt files, embeds them with the same model, and stores them in a separate collection. It then runs both targeted queries just on the new collection as well as cross-corpus queries that search the starter and new collections together.

retriever.py embeds the user question, compares it against stored embeddings with cosing similarity, returns the top-k most similar passages, puts all the results together, and ranks them.

generator.py formats the retrieved passages into numbered blocks, sends them to an Ollama chat model, and requires the answer to use only the retrieved context with bracketed citations.

config.py stores the configuration values.

### II. Query Results

#### Part 1

| Query id / text | Top-k sources (title — url, sim) | Similarity scores | Answer (first two sentences) | Grounded? |
| --- | --- | --- | --- | --- |
| p1_q1<br>When was basketball invented? | [1] Shot put (sim=0.385)<br>[2] Rugby football (sim=0.382)<br>[3] Badminton (sim=0.381)<br>[4] Dodgeball (sim=0.367) | 0.385, 0.382, 0.381, 0.367 | I do not know based on the provided context. | yes |
| p1_q2<br>Who was Alan Turing and what is he known for? | [1] Turing test (sim=0.534)<br>[2] Alan Turing (sim=0.530)<br>[3] Artificial intelligence (sim=0.465)<br>[4] Anthony Burgess (sim=0.413) | 0.534, 0.530, 0.465, 0.413 | Alan Turing was an English mathematician and computer scientist. He is known for proposing "can machines think?" [3], creating the Turing test [3], and contributions to artificial intelligence. | yes |
| p1_q3<br>What causes earthquakes? | [1] Earthquake (sim=0.636)<br>[2] List of earthquakes (sim=0.496)<br>[3] San Andreas Fault (sim=0.457)<br>[4] Volcanism (sim=0.443) | 0.636, 0.496, 0.457, 0.443 | Earthquakes occur when tectonic plates suddenly break free, so they start moving quickly [1]. This sudden release of stress sends waves of energy through the Earth [1]. | yes |
| p1_q4<br>How does a vaccine work? | [1] Vaccine (sim=0.721)<br>[2] Vaccination (sim=0.626)<br>[3] Immunity (medical) (sim=0.560)<br>[4] Immunology (sim=0.427) | 0.721, 0.626, 0.560, 0.427 | A vaccine works by showing the immune system something similar to a particular virus or bacteria, which helps the immune system be stronger when fighting against the real infection. | yes |
| p1_q5<br>What is the capital of Bolivia? | [1] Bolivia (sim=0.617)<br>[2] Colombia (sim=0.493)<br>[3] Paraguay (sim=0.478)<br>[4] Honduras (sim=0.452) | 0.617, 0.493, 0.478, 0.452 | The capital of Bolivia is not explicitly stated in the provided context passages. However, it is mentioned that Luis Alberto Arce Catacora became president of Bolivia in November 2020. | no |
| p1_q6<br>What was the French Revolution? | [1] Napoleon (sim=0.475)<br>[2] July 14 (sim=0.452)<br>[3] July 3 (sim=0.431)<br>[4] Dominique de Villepin (sim=0.417) | 0.475, 0.452, 0.431, 0.417 | The French Revolution was a period of significant social and political upheaval in France that began in 1789 and lasted until 1799. It was sparked by financial crisis, social inequality, and Enlightenment ideas. | no |
| p1_q7<br>How do bees make honey? | [1] Honeycomb (sim=0.691)<br>[2] Honey (sim=0.673)<br>[3] Bee (sim=0.610)<br>[4] Beekeeping (sim=0.567) | 0.691, 0.673, 0.610, 0.567 | Bees collect nectar from flowers [2], and then mix it with enzymes to create honey [2]. They store the honey in small hexagonal cells within their honeycomb [1]. | yes |
| p1_q8<br>What are Van Gogh's most famous works? | [1] Vincent van Gogh (sim=0.566)<br>[2] Painting (sim=0.404)<br>[3] Karel Appel (sim=0.401)<br>[4] Arles (sim=0.393) | 0.566, 0.404, 0.401, 0.393 | According to the provided context, Vincent van Gogh's most famous work mentioned is "The Potato Eaters" [1], painted in 1885. It is also mentioned he painted "Sunflowers" in Arles [4]. | yes |
| p1_q9<br>How many moons does Saturn have? | [1] Saturn (sim=0.704)<br>[2] Jupiter (sim=0.552)<br>[3] Phoebe (moon) (sim=0.492)<br>[4] List of planets (sim=0.482) | 0.704, 0.552, 0.492, 0.482 | Saturn has 145 known moons orbiting the planet. | no |
| p1_q10<br>What is the difference between a crab and a lobster? | [1] Seafood (sim=0.421)<br>[2] Starfish (sim=0.397)<br>[3] Whale shark (sim=0.384)<br>[4] Whale (sim=0.374) | 0.421, 0.397, 0.384, 0.374 | I do not know based on the provided context. | yes |

2 of the rows are correct refusals, meaning that it correctly said it did not know based on the information in the articles it has. 4 rows show strong retrieval & citation. 1 row (Q8) cites 2 separate articles, using multiple sources to answer the question. The 3 nos are interesting pipeline failures that will be reflected on in another section.

#### Part 2

Five new items added: `01_william_conqueror.txt`, `02_richard_lionheart.txt`, `03_henry_viii.txt`, `04_elizabeth_i.txt`, `05_queen_victoria.txt`.

Targeted (limited to only new items):

| Query id / text | Top-k sources (title, origin, sim) | Similarity scores | Answer (first two sentences) | Origin mix | Grounded? |
| --- | --- | --- | --- | --- | --- |
| p2_t1<br>How did the crossbow wound that killed Richard the Lionheart happen, and who shot him? | [1] Richard I (new_item, sim=0.423)<br>[2] William (new_item, 0.240)<br>[3] Henry VIII (new_item, 0.185)<br>[4] Elizabeth I (new_item, 0.103) | 0.423, 0.240, 0.185, 0.103 | I do not know based on the provided context. | new items only | yes (refusal) |
| p2_t2<br>What was the exact ransom paid for Richard I's release from captivity, and how was it raised in England? | [1] Richard I (new_item, 0.424)<br>[2] William (new_item, 0.366)<br>[3] Elizabeth I (new_item, 0.287)<br>[4] Henry VIII (new_item, 0.201) | 0.424, 0.366, 0.287, 0.201 | I do not know based on the provided context. | new items only | yes (refusal) |
| p2_t3<br>Why did Henry VIII believe his marriage to Catherine of Aragon was cursed, and which Bible verse did he cite? | [1] Henry VIII (new_item, 0.615)<br>[2] Richard I (new_item, 0.327)<br>[3] Elizabeth I (new_item, 0.316)<br>[4] William (new_item, 0.308) | 0.615, 0.327, 0.316, 0.308 | Henry VIII believed his marriage to Catherine of Aragon was cursed because she failed to produce a male heir, despite having given birth to Princess Mary. However, the provided context does not mention any specific Bible verse that Henry VIII cited. | new items only | no |
| p2_t4<br>What did Queen Elizabeth I say in her speech to the troops at Tilbury in 1588? | [1] Elizabeth I (new_item, 0.468)<br>[2] William (new_item, 0.275)<br>[3] Victoria (new_item, 0.236)<br>[4] Richard I (new_item, 0.217) | 0.468, 0.275, 0.236, 0.217 | I do not know based on the provided context. | new items only | yes (refusal) |
| p2_t5<br>How many children did Queen Victoria have, and why was she called "the grandmother of Europe"? | [1] Victoria (new_item, 0.689)<br>[2] Elizabeth I (new_item, 0.327)<br>[3] Henry VIII (new_item, 0.271)<br>[4] Richard I (new_item, 0.202) | 0.689, 0.327, 0.271, 0.202 | Queen Victoria had nine children. She was called "the Grandmother of Europe" because her descendants married into the royal families of many European countries. | new items only | yes |

Cross-corpus:
| Query id / text | Top-k sources (title, origin, sim) | Similarity scores | Answer (first two sentences) | Origin mix | Grounded? |
| --- | --- | --- | --- | --- | --- |
| p2_c1<br>What were some major turning points in English history between the Middle Ages and the modern era? | [1] Middle Ages (starter, 0.495)<br>[2] 16th century (starter, 0.434)<br>[3] Industrial Revolution (starter, 0.368)<br>[4] Geoffrey Chaucer (starter, 0.350) | 0.495, 0.434, 0.368, 0.350 | The Middle Ages [1] did not have any specific "turning points" as it was a period of transition from the fall of Rome to early modern Europe. However, some significant events occurred during this time including the end of the Western Roman Empire in 476 [1]. | **starter only** | yes |
| p2_c2<br>How has the English monarchy changed its relationship with the Catholic Church over the centuries? | [1] Dissolution of the monasteries (starter, 0.528)<br>[2] Monarchy (starter, 0.475)<br>[3] 1559 (starter, 0.427)<br>[4] Edward VI of England (starter, 0.421) | 0.528, 0.475, 0.427, 0.421 | The English monarchy's relationship with the Catholic Church has undergone significant changes throughout history. Initially, the English monarchy was closely tied to the Catholic Church. | **starter only** | no |
| p2_c3<br>What were the most famous military victories in English history? | [1] 1651 (starter, 0.491)<br>[2] September 14 (starter, 0.469)<br>[3] September 3 (starter, 0.463)<br>[4] June 28 (starter, 0.460) | 0.491, 0.469, 0.463, 0.460 | The most famous military victories in English history mentioned in the provided context are: the Battle of Worcester (1651), where Charles II of England was defeated, marking the last main battle of the English Civil War [1]. | **starter only** | no |
| p2_c4<br>How did the British Empire grow during the 19th century, and what role did the monarchy play? | [1] Empire (starter, 0.471)<br>[2] Kingdom of Great Britain (starter, 0.467)<br>[3] Industrial Revolution (starter, 0.405)<br>[4] 1715 (starter, 0.398) | 0.471, 0.467, 0.405, 0.398 | The British Empire grew by sailing to distant places and conquering them [1]. The empire was largely controlled by the United Kingdom's government. | **starter only** | yes |
| p2_c5<br>What were some famous royal marriages in European history? | [1] April 23 (starter, 0.475)<br>[2] Elizabeth of York (starter, 0.437)<br>[3] Isabelle of Hainaut (starter, 0.436)<br>[4] Catherine of Aragon (starter, 0.434) | 0.475, 0.437, 0.436, 0.434 | Here are some notable royal marriages mentioned in the context: the marriage between Elizabeth of York and King Henry VII of England, which united the House of Plantagenet and the House of Lancaster [2]; the marriage between Catherine of Aragon and Arthur, Prince of Wales [4]. | **starter only** | yes |

Targeted new item retriever worked pretty well overall, with all targeted queries retrieving the correct monarch article as the top result. It generally refused correctly if the context lacked specific details. The biggest targeted failure was the Henry VIII bible question, where the model speculated rather than declining to answer.

For the cross corpus retrieval, it STRONGLY preferred the wikipedia collection. All 5 queries retrieved only the wikipedia sources, suggesting the starter corpus dominated broader historical context.

### III. Conclusions

The system worked pretty well as a basic RAG pipeline. Retrieval consistently finds relevant sources, with 14/20 answers marked grounded. The starter wikipedia corpus produced mostly grounded answers, especially if the quety had a clear match. Weaker retrieval led to refusals or unsupported answers when the correct information was lacking. For part 2, queries usually picked the correct new article as the top result. However, cross-corpus queries showed that the much larger wikipedia corpus tended to dominate retrieval, preventing the smaller custom collection from appering in the top results.

When the right context was retrieved, the generator usually answered well, but when context was incomplete, it either refused directly or filled in details from outside knowledge.