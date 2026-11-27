# Trabalho Prático III — Controle de um Robô Coletor de Lixo com Aprendizado por Reforço (Q-Learning)

**Universidade Federal de Minas Gerais (UFMG)**  
**Departamento de Engenharia Elétrica (DEE)**  
**Disciplina:** Fundamentos de Inteligência Artificial — Semestre 2026/2  
**Professores:** Cristiano Leite de Castro · João Pedro Campos  
**Aluno:** Cauê Rodrigues Campos

---

## 1. Tarefa 1 — Modelagem do Problema como MDP

Antes da implementação, formalizamos o controle do robô coletor de lixo **Marvin** como um Processo de Decisão de Markov (MDP), adotando a notação da Seção 4 do enunciado ($\mathcal{S}$, $\mathcal{A}(s)$, $T(s, a, s')$, $R(s, a, s')$, $\gamma$, $s_{\text{start}}$, $Q^\star$, $V^\star$, $\pi^\star$, $\hat{Q}^\star$, $\pi_{\text{act}}$, $\alpha$, $\epsilon$).

### (a) Espaço de Estados $\mathcal{S}$ e Dimensão da *Q-table*

Adota-se a **representação perceptual local**, na qual cada estado $s \in \mathcal{S}$ corresponde à quíntupla observada diretamente pelos sensores de Marvin:

$$s = (c_{\text{atual}}, c_N, c_S, c_L, c_O)$$

* **Domínio das células adjacentes ($c_d$, $d \in \{N, S, L, O\}$):** podem conter espaço vazio ($0$), lixo ($+1$) ou parede/fronteira ($-1$), totalizando $3$ possibilidades por direção.
* **Domínio da célula atual ($c_{\text{atual}}$):** restringe-se a $c_{\text{atual}} \in \{\text{vazio (0)}, \text{lixo (+1)}\}$ ($2$ possibilidades), pois o estado inicial $s_{\text{start}} = (0,0)$ é garantidamente livre de parede e Marvin não pode ocupar células de parede ($-1$).

Pelo princípio fundamental da contagem:

$$|\mathcal{S}| = 2 \times 3^4 = 2 \times 81 = 162 \text{ estados}$$

Com $|\mathcal{A}| = 7$ ações disponíveis, a matriz $\hat{Q}^\star(s, a)$ (*Q-table*) possui:

$$|\mathcal{S}| \times |\mathcal{A}| = 162 \times 7 = 1134 \text{ entradas}$$

**Justificativa da escolha:**
1. **Observabilidade parcial:** Marvin não tem acesso às coordenadas globais $(x, y)$, decidindo estritamente com base na percepção local imediata.
2. **Propriedade de Markov e tratabilidade:** Usar apenas $(x, y)$ violaria a propriedade de Markov, pois a melhor ação em $(x, y)$ depende de quais células ainda possuem lixo. Tornar a representação espacial Markoviana exigiria codificar a configuração booleana de lixo em toda a grade ($2500 \times 2^{2500}$ estados), o que é computacionalmente intratável (*maldição da dimensionalidade*).
3. **Generalização eficiente:** A agregação perceptual transfere imediatamente o aprendizado entre regiões distintas da grade $50 \times 50$, permitindo que as $1134$ entradas sejam amplamente visitadas no orçamento de $K \times H = 500 \times 1000 = 500.000$ passos.

### (b) Conjunto de Ações $\mathcal{A}(s)$ e Independência de Estado

$$\mathcal{A}(s) = \mathcal{A} = \{\text{norte}, \text{sul}, \text{leste}, \text{oeste}, \text{aleatória}, \text{parado}, \text{coletar}\}, \quad |\mathcal{A}| = 7$$

O conjunto de ações independe de $s$ porque restrições físicas (paredes ou fronteiras) não removem ações a priori; todas as 7 ações permanecem disponíveis em qualquer célula. Tentativas inválidas (colisão com parede/borda ou coleta em espaço vazio) são tratadas pela dinâmica de transição (Marvin permanece no lugar) e pela função de recompensa (penalidades), cabendo ao agente **aprender** quais ações evitar em cada contexto perceptual.

### (c) Função de Recompensa $R(s, a, s')$

Definindo $\text{colisão}(s, d)$ como verdadeira quando o deslocamento na direção $d$ atinge uma parede interna ou a borda da grade:

$$R(s, a, s') = \begin{cases}
+10, & \text{se } a = \text{coletar} \text{ e } c_{\text{atual}} = \text{lixo} \\
-1, & \text{se } a = \text{coletar} \text{ e } c_{\text{atual}} = \text{vazio} \\
-5, & \text{se } a \in \{\text{norte, sul, leste, oeste}\} \text{ e } \text{colisão}(s, a) \\
-5, & \text{se } a = \text{aleatória} \text{ e a direção sorteada resultar em colisão} \\
0, & \text{caso contrário (movimentos válidos ou } a = \text{parado)}
\end{cases}$$

### (d) Função de Transição $T(s, a, s')$ e Estocasticidade

* **Ações determinísticas ($6$ ações):** `norte`, `sul`, `leste`, `oeste`, `parado` e `coletar` produzem efeito estritamente determinístico na grade física subjacente ($T(s_{\text{grid}}, a, s'_{\text{grid}}) = 1$ para o estado físico resultante e $0$ para os demais).
* **Única ação estocástica ($1$ ação):** `aleatória` sorteia uniformemente uma das quatro direções cardeais com probabilidade $1/4 = 0{,}25$. Sendo $f(s_{\text{grid}}, d)$ o resultado determinístico do movimento na direção $d$:
  $$T(s_{\text{grid}}, \text{aleatória}, s'_{\text{grid}}) = \frac{1}{4} \sum_{d \in \{N, S, L, O\}} \mathbb{I}\big(f(s_{\text{grid}}, d) = s'_{\text{grid}}\big)$$

### (e) Escolha e Justificativa do Fator de Desconto $\gamma$

Adota-se **$\gamma = 0{,}9$**. Um valor $\gamma = 0$ tornaria Marvin míope (incapaz de valorizar movimentos de recompensa $0$ que levam a uma célula com lixo no passo seguinte), enquanto $\gamma = 1$ em um problema sem estado terminal absorvente aumentaria a variância e faria os valores crescerem sem cota. Com $\gamma = 0{,}9$, estabelece-se um horizonte efetivo balanceado de $\frac{1}{1-\gamma} = 10$ passos, permitindo planejamento local de sequências de navegação e coleta com estabilidade numérica.

### (f) $\text{IsEnd}(s)$, Horizonte Fixo $H = 1000$ e Efeito na Eq. (2)

Não existe estado terminal absorvente intrínseco ($\text{IsEnd}(s) = \text{Falso}$ para todo $s \in \mathcal{S}$). O episódio encerra exclusivamente pelo limite externo $H = 1000$, que não integra o estado perceptual $s$. Portanto, **a atualização de Q-Learning (Eq. 2) é aplicada identicamente em todos os passos, inclusive $t = 1000$**, preservando o termo de *bootstrapping* $\gamma \max_{a' \in \mathcal{A}(s')} \hat{Q}^\star(s', a')$. Zerar esse termo em $t = 1000$ introduziria viés artificial negativo nos estados visitados ao final do episódio.

---

## 2. Tarefa 2 — Implementação e Estratégias Adotadas

O simulador e o agente foram implementados em [marvin_q_learning_tp3.ipynb](file:///C:/Users/caue_/Downloads/TP3_FUNDIA/marvin_q_learning_tp3.ipynb) com validação via testes unitários automatizados:

* **Ambiente (`Environment`):** grade $50 \times 50$ (`grid[y, x]`, origem `(0, 0)` no canto superior esquerdo e `y` crescendo para baixo), com densidade de paredes internas de **$8\%$ ($200$ células)** e densidade de lixo de **$10\%$ ($250$ células por episódio)**, valores compatíveis com o recorte ilustrativo do enunciado (Figura 2). As paredes internas são geradas por execução garantindo que $(0, 0)$ seja livre e que $(1, 0)$ e $(0, 1)$ não fiquem ambos bloqueados; a cada `reset()`, Marvin retorna a $(0, 0)$ e os $250$ lixos são redistribuídos aleatoriamente nas células ocupáveis.
* **Codificação de estados:** mapeamento bijetivo exato `percept_to_state_id` / `state_id_to_percept` entre $(c_{\text{atual}}, c_N, c_S, c_L, c_O)$ e $\{0, \dots, 161\}$, verificado para todos os 162 estados.
* **Agente (`QLearningAgent`):** *Q-table* armazenada como matriz NumPy $162 \times 7$ inicializada em $Q_0 = 0$; política $\epsilon$-greedy (Eq. 4) com desempate aleatório uniforme entre ações de maior $\hat{Q}^\star$; atualização pela Eq. (2) com **$\alpha = 0{,}1$** (compromisso padrão entre velocidade de adaptação e suavização do ruído das transições perceptuais), **$\gamma = 0{,}9$**, **$K = 500$** episódios e **$H = 1000$** passos.
* **Reprodutibilidade e agregação:** todos os experimentos agregam **$N = 5$ execuções independentes** (`seeds = [42, 43, 44, 45, 46]`), reportando média e desvio padrão.

---

## 3. Tarefa 3 — Treinamento e Curvas de Aprendizado

Na configuração base com agenda exponencial ($\epsilon_k = \max(0{,}01,\ 1{,}0 \cdot 0{,}99^k)$, 5 execuções agregadas):

| Métrica (média de 5 execuções, $H = 1000$) | Início (Ep. 1–50) | Final (Ep. 451–500) | Variação / Destaque |
| :--- | :---: | :---: | :---: |
| **Recompensa total por episódio (pontos)** | $-183{,}36$ | **$285{,}57 \pm 18{,}46$** | Melhor ep.: $713{,}6$ (máx. $870$) |
| **Lixos coletados com sucesso (+10 pts)** | $23{,}8$ | $29{,}5$ | Pico de $\approx 43$ por volta do ep. 150 |
| **Coletas malsucedidas em vão (-1 pt)** | $103{,}5$ | **$2{,}1$** | Redução de **$98{,}0\%$** |
| **Movimentos inválidos / colisões (-5 pts)** | $63{,}5$ | **$1{,}5$** | Redução de **$97{,}6\%$** |
| **Cobertura da *Q-table* (ao fim de 500 ep.)** | — | **$799{,}0 / 1134$ ($70{,}46\% \pm 1{,}46\%$)** | Teto alcançável: $1120/1134$ ($98{,}77\%$) |

![Curva de Aprendizado — Tarefa 3(a)](figuras/tarefa3a_curva_recompensa.png)

![Diagnóstico de Eventos — Tarefa 3(b)](figuras/tarefa3b_metricas_diagnostico.png)

**Análise diagnóstica:**
* Nos primeiros 50 episódios, $\epsilon_k \in [0{,}61,\ 0{,}99]$ faz Marvin executar muitas ações aleatórias, acumulando em média $103{,}5$ coletas em vão e $63{,}5$ colisões (recompensa média $-183{,}36$). A recompensa cruza zero por volta do episódio 60 e estabiliza em $+285{,}57$ nos 50 episódios finais.
* As séries diagnósticas revelam um fenômeno importante: embora a recompensa suba continuamente pela eliminação quase total de penalidades ($-98\%$ em coletas em vão e colisões), o número médio de lixos coletados atinge pico de $\approx 43$ próximo ao episódio 150 ($\epsilon \approx 0{,}22$) e depois acomoda-se em $\approx 30$. Isso ocorre porque, com $\epsilon$ moderado, ações exploratórias ocasionais retiram Marvin de oscilações locais em regiões vazias, permitindo cobrir mais área da grade $50\times 50$; com $\epsilon \to 0{,}01$, o agente quase não erra, porém fica mais sujeito a loops locais da política determinística.
* Quanto à **cobertura da *Q-table*** ($70{,}46\%$), note-se que $2$ estados ($14$ pares) correspondem a quatro paredes simultâneas e são fisicamente inalcançáveis; além disso, com $10\%$ de lixo e $8\%$ de paredes, percepções combinando 3 ou 4 lixos adjacentes têm probabilidade de ocorrência de $0{,}1^3 = 0{,}1\%$ a $0{,}1^4 = 0{,}01\%$, permanecendo naturalmente raras.

---

## 4. Tarefa 4 — Exploração *versus* Explotação

Mantendo fixos $\alpha = 0{,}1$, $\gamma = 0{,}9$, $K = 500$ e $H = 1000$, avaliamos o impacto exclusivo da estratégia de exploração.

### (a) Varredura de $\epsilon$ Fixo

| $\epsilon$ | Recomp. média (últimos 50 ep.) | Melhor episódio (média / máx.) | % da *Q-table* visitada |
| :---: | :---: | :---: | :---: |
| **0,00** | $4{,}32 \pm 3{,}32$ | $61{,}8$ / $125$ | $18{,}29\% \pm 4{,}70\%$ |
| **0,01** | $246{,}14 \pm 37{,}34$ | $573{,}0$ / $649$ | $47{,}67\% \pm 2{,}12\%$ |
| **0,05** | **$280{,}24 \pm 14{,}33$** | **$697{,}0$ / $766$** | $57{,}74\% \pm 2{,}52\%$ |
| **0,10** | $266{,}32 \pm 26{,}43$ | $649{,}6$ / $699$ | $62{,}73\% \pm 1{,}12\%$ |
| **0,30** | $228{,}13 \pm 34{,}98$ | $572{,}0$ / $620$ | $73{,}42\% \pm 0{,}94\%$ |
| **1,00** | $-494{,}78 \pm 30{,}12$ | $-175{,}4$ / $-144$ | **$80{,}26\% \pm 1{,}33\%$** |

![Varredura de Epsilon Fixo — Tarefa 4(a)](figuras/tarefa4a_varredura_epsilon.png)

**Por que os extremos $\epsilon = 0$ e $\epsilon = 1$ falham por motivos opostos:**
* **$\epsilon = 0$ (explotação pura / subexploração):** atinge recompensa média de apenas **$4{,}32$ pontos** e visita somente **$18{,}29\%$** da *Q-table* ($207{,}4/1134$ pares). Sem exploração deliberada, assim que o agente experimenta penalidades em movimentos ou coletas, a ação `parado` (valor $0$) ou pequenos ciclos estéreis tornam-se localmente ótimos, causando convergência prematura antes de descobrir sequências lucrativas de coleta.
* **$\epsilon = 1$ (exploração pura / ausência de explotação):** alcança a **maior cobertura da *Q-table*** (**$80{,}26\%$**, $910{,}2$ pares), porém obtém desempenho catastrófico de **$-494{,}78$ pontos** (melhor episódio médio de $-175{,}4$). O agente até aprende bons Q-valores *off-policy*, mas como escolhe ações aleatórias em $100\%$ dos passos, jamais converte o conhecimento adquirido em recompensa, acumulando colisões ($-5$) e coletas em vão ($-1$).
* **Região ótima de $\epsilon$ fixo:** valores moderados ($\epsilon = 0{,}05$ e $\epsilon = 0{,}10$) equilibram o compromisso, atingindo o pico de **$280{,}24$ pontos** em $\epsilon = 0{,}05$.

### (b) Políticas de Decaimento ($\epsilon_{\min} = 0{,}01$)

| Agenda de $\epsilon_k$ | Ep. 1–50 | Ep. 51–150 | Ep. 151–300 | Ep. 301–450 | **Ep. 451–500** | Melhor ep. (méd. / máx.) | % *Q-table* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Constante** ($0{,}1$) | $187{,}0$ | **$263{,}5$** | $269{,}7$ | $266{,}9$ | $266{,}3 \pm 26{,}4$ | $649{,}6$ / $699$ | $62{,}73\%$ |
| **Exponencial** ($\max(0{,}01, 0{,}99^k)$) | $-183{,}4$ | $154{,}5$ | $267{,}2$ | **$281{,}0$** | **$285{,}6 \pm 18{,}5$** | **$713{,}6$ / $870$** | **$70{,}46\%$** |
| **Harmônica** ($\max(0{,}01, 1/k)$) | **$217{,}6$** | $256{,}2$ | **$276{,}5$** | $280{,}1$ | $265{,}9 \pm 8{,}6$ | $631{,}8$ / $682$ | $49{,}21\%$ |

![Comparação de Agendas de Decaimento — Tarefa 4(b)](figuras/tarefa4b_agendas_decaimento.png)

**Qual agenda é melhor e em que fase cada uma leva vantagem:**
1. **Fase inicial (Ep. 1–50):** a agenda **harmônica** ($1/k$) lidera com folga ($+217{,}6$ pts), seguida pela **constante** ($+187{,}0$), porque $1/k$ cai abaixo de $0{,}05$ já no episódio 20 e passa a explotar quase imediatamente. A **exponencial** ainda explora intensamente ($\epsilon_k > 0{,}60$), sofrendo forte penalidade inicial ($-183{,}4$).
2. **Fase intermediária (Ep. 51–300):** **constante** e **harmônica** mantêm patamar elevado ($\approx 260\text{–}277$ pts), enquanto a **exponencial** cresce rapidamente e empata por volta do episódio 230, quando $0{,}99^k$ cruza $0{,}10$.
3. **Fase final (Ep. 301–500) — Melhor agenda global:** a **agenda exponencial** supera as demais tanto em recompensa final (**$285{,}6 \pm 18{,}5$ pts**), quanto em melhor episódio (**$713{,}6$**, pico **$870$**) e cobertura da *Q-table* (**$70{,}46\%$**). A constante paga permanentemente um "imposto" de $10\%$ de ações aleatórias (nunca cessa penalidades), enquanto a harmônica decai cedo demais e visita menos da metade da *Q-table* ($49{,}21\%$), limitando seu teto de aprendizado. A exponencial investe em exploração ampla no início para colher a melhor política no longo prazo.

---

## 5. Tarefa 5 — A Política Aprendida

Extraímos $\hat{\pi}(s) = \arg\max_a \hat{Q}^\star(s, a)$ da melhor configuração da Tarefa 4 (**agenda exponencial**, seed 42, cobertura de $786/1134 = 69{,}31\%$).

### Avaliação Gulosa ($\epsilon = 0$, 50 episódios inéditos) e Auditoria Global

* **Desempenho guloso ($\epsilon = 0$):** recompensa média de **$196{,}40 \pm 172{,}03$ pontos** ($19{,}64 \pm 17{,}20$ lixos coletados por episódio), com **$0{,}00$ coletas em vão** e **$0{,}00$ colisões com paredes** ao longo de $50.000$ passos de teste.
* **Auditoria por categoria de estado perceptual:**
  1. **$c_{\text{atual}} = \text{lixo}$ ($68/80$ alcançáveis visitados):** nos 12 estados mais frequentes (que concentram a imensa maioria das visitas reais), Marvin escolhe **`coletar` em $100\%$ dos casos** ($\hat{Q}^\star \in [11{,}9,\ 23{,}1]$ — chegando a $\approx 22{,}5$ quando há lixo adjacente logo em seguida). No agregado dos 68 visitados, `coletar` ocorre em $47/68$ ($69{,}1\%$); os 21 restantes são configurações extremamente raras visitadas apenas 1–3 vezes durante o treino.
  2. **$c_{\text{atual}} = \text{vazio}$ com lixo adjacente ($61/65$ visitados):** Marvin move-se diretamente para uma célula vizinha com lixo em **$57/61$ estados ($93{,}4\%$)** — e em $100\%$ dos casos canônicos visitados (incluindo o exemplo da Fig. 3 do enunciado: `(vazio, parede, vazio, lixo, vazio)` $\to$ `leste`, $\hat{Q}^\star = 13{,}36$).
  3. **$c_{\text{atual}} = \text{vazio}$ cercado por 1 a 3 paredes sem lixo ($14/14$ visitados):** evita colisões e coletas em vão em **$14/14$ ($100{,}0\%$)** — em todos os 4 becos sem saída (3 paredes), escolhe exatamente a única direção livre.
  4. **Estado tudo vazio `(vazio, vazio, vazio, vazio, vazio)` ($224.485$ visitas):** Marvin aprendeu espontaneamente a ação **`aleatória`** ($\hat{V}^\star = 2{,}55$), uma estratégia inteligente que não possui risco de colisão em espaço aberto e previne ciclos determinísticos triviais.

### Amostragem Significativa da Política $\hat{\pi}(s)$

**Tabela 5.1 — Estados com $c_{\text{atual}} = \text{lixo}$ (top 10 mais visitados) e casos canônicos com lixo adjacente:**

| ID | Estado $(c_{\text{atual}}, c_N, c_S, c_L, c_O)$ | Visitas | Ação $\hat{\pi}(s)$ | $\hat{Q}^\star(s, \hat{\pi})$ |
| :---: | :--- | :---: | :---: | :---: |
| 81 | `(lixo, vazio, vazio, vazio, vazio)` | 11219 | **coletar** | 14,82 |
| 27 | `(lixo, vazio, vazio, vazio, parede)` | 1520 | **coletar** | 12,78 |
| 63 | `(lixo, vazio, vazio, parede, vazio)` | 1448 | **coletar** | 12,55 |
| 75 | `(lixo, vazio, parede, vazio, vazio)` | 1360 | **coletar** | 13,30 |
| 79 | `(lixo, parede, vazio, vazio, vazio)` | 1336 | **coletar** | 13,12 |
| 99 | `(lixo, vazio, vazio, lixo, vazio)` | 1129 | **coletar** | 22,68 |
| 87 | `(lixo, vazio, lixo, vazio, vazio)` | 985 | **coletar** | 22,56 |
| 135 | `(lixo, vazio, vazio, vazio, lixo)` | 751 | **coletar** | 23,09 |
| 83 | `(lixo, lixo, vazio, vazio, vazio)` | 732 | **coletar** | 22,52 |
| 21 | `(lixo, vazio, parede, vazio, parede)` | 316 | **coletar** | 11,92 |
| 82 | `(vazio, lixo, vazio, vazio, vazio)` | 4319 | **norte** | 13,66 |
| 86 | `(vazio, vazio, lixo, vazio, vazio)` | 6513 | **sul** | 14,45 |
| 98 | `(vazio, vazio, vazio, lixo, vazio)` | 6212 | **leste** | 13,40 |
| 134 | `(vazio, vazio, vazio, vazio, lixo)` | 4410 | **oeste** | 14,46 |
| 96 | `(vazio, parede, vazio, lixo, vazio)` *(Fig. 3)* | 783 | **leste** | 13,36 |
| 30 | `(vazio, parede, lixo, vazio, parede)` | 145 | **sul** | 11,93 |

**Tabela 5.2 — Todos os 15 estados alcançáveis sem lixo ($0$ a $3$ paredes adjacentes):**

| ID | Paredes | Estado $(c_{\text{atual}}, c_N, c_S, c_L, c_O)$ | Visitas | Ação $\hat{\pi}(s)$ | $\hat{Q}^\star(s, \hat{\pi})$ |
| :---: | :---: | :--- | :---: | :---: | :---: |
| 80 | 0 | `(vazio, vazio, vazio, vazio, vazio)` | 224485 | **aleatória** | 2,55 |
| 26 | 1 | `(vazio, vazio, vazio, vazio, parede)` | 41956 | **leste** | 3,10 |
| 62 | 1 | `(vazio, vazio, vazio, parede, vazio)` | 43258 | **oeste** | 2,27 |
| 74 | 1 | `(vazio, vazio, parede, vazio, vazio)` | 40054 | **leste** | 4,28 |
| 78 | 1 | `(vazio, parede, vazio, vazio, vazio)` | 34104 | **sul** | 3,71 |
| 8 | 2 | `(vazio, vazio, vazio, parede, parede)` | 6438 | **sul** | 1,35 |
| 20 | 2 | `(vazio, vazio, parede, vazio, parede)` | 8387 | **leste** | 3,79 |
| 24 | 2 | `(vazio, parede, vazio, vazio, parede)` | 9090 | **sul** | 4,30 |
| 56 | 2 | `(vazio, vazio, parede, parede, vazio)` | 17848 | **norte** | 1,40 |
| 60 | 2 | `(vazio, parede, vazio, parede, vazio)` | 9540 | **oeste** | 2,00 |
| 72 | 2 | `(vazio, parede, parede, vazio, vazio)` | 6017 | **leste** | 3,94 |
| 2 | 3 | `(vazio, vazio, parede, parede, parede)` | 100 | **norte** | 2,80 |
| 6 | 3 | `(vazio, parede, vazio, parede, parede)` | 1089 | **sul** | 1,42 |
| 18 | 3 | `(vazio, parede, parede, vazio, parede)` | 432 | **leste** | 2,01 |
| 54 | 3 | `(vazio, parede, parede, parede, vazio)` | 48 | **oeste** | 4,02 |

![Análise da Política Aprendida — Tarefa 5](figuras/tarefa5_politica_aprendida.png)

---

## 6. Discussão dos Resultados e Limitações da Modelagem

Os resultados confirmam que o Q-Learning tabular sobre o espaço perceptual local ($162 \times 7$) aprende uma política altamente coerente sem conhecer $T$ nem $R$: Marvin coleta lixo presente com confiabilidade, move-se imediatamente para lixo adjacente, respeita todas as paredes/becos com taxa de erro nula em avaliação gulosa ($0{,}00$ colisões e $0{,}00$ coletas em vão) e adota `aleatória` em áreas abertas.

Entretanto, duas **limitações estruturais da modelagem** ficam evidentes nos números:
1. **Oscilações determinísticas (*aliasing* perceptual / ausência de memória):** na avaliação gulosa ($\epsilon = 0$), a recompensa cai de $285{,}6$ (com $\epsilon = 0{,}01$) para $196{,}4 \pm 172{,}0$ (coletando apenas $7{,}9\%$ dos $250$ lixos). Como a política determinística em estados com paredes é puramente reativa (por exemplo, ID 26 com parede a oeste escolhe `leste`, enquanto ID 62 com parede a leste escolhe `oeste`), em certos corredores ou entre paredes próximas Marvin pode entrar em ciclos fechados sem lixo até o fim dos 1000 passos — o que explica o alto desvio padrão ($\pm 172{,}0$) e o fato de um pequeno $\epsilon \approx 0{,}01\text{–}0{,}05$ ajudar a quebrar loops.
2. **Viés de amostragem em estados raros e visão de curto alcance:** estados com combinações raras de múltiplos lixos e paredes recebem pouquíssimas visitas em 500 episódios (cobertura $\approx 70\%$), e a ausência de memória ou sensores de alcance maior impede busca sistemática na grade $50 \times 50$ (varredura em serpentina ou retorno a regiões não visitadas). Extensões naturais incluem incluir a última ação executada no estado, adotar políticas estocásticas (ex.: *softmax*/Boltzmann) ou ampliar o campo sensorial com aproximação de função.

---

## Referências

* **CASTRO, C. L.; CAMPOS, J. P.** *Notas de aula: MDPs and Reinforcement Learning — Partes 1 e 2*. Fundamentos de Inteligência Artificial, DEE/UFMG, 2026.
* **MITCHELL, M.** *Complexity: A Guided Tour*. Oxford University Press, 2009. (Cap. 9 — O robô Robby).
* **RUSSELL, S.; NORVIG, P.** *Artificial Intelligence: A Modern Approach*. Pearson, 2016. (Caps. 17 e 21).
* **SUTTON, R. S.; BARTO, A. G.** *Reinforcement Learning: An Introduction*. 2. ed. MIT Press, 2018. (Caps. 2 e 6).
