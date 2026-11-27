# Relatório: Trabalho Prático III - Fundamentos de Inteligência Artificial (2026/2)
## Tarefa 1 — Modelagem do Problema como MDP

Antes de escrever qualquer linha de código, formalizamos o problema de controle do robô coletor de lixo Marvin como um Processo de Decisão de Markov (MDP), definindo seus componentes estruturais fundamentais.

---

### (a) Definição do Espaço de Estados $\mathcal{S}$ e Dimensão da Q-table

Adota-se a **representação perceptual local**, na qual cada estado $s \in \mathcal{S}$ corresponde à quíntupla observada diretamente pelos sensores de Marvin:

$$s = (c_{\text{atual}}, c_N, c_S, c_L, c_O)$$

* **Domínio das células adjacentes ($c_d$):** As posições ao norte, sul, leste e oeste ($d \in \{N, S, L, O\}$) podem conter espaço vazio ($0$), lixo ($+1$) ou parede/obstáculo interno/fronteira ($-1$), totalizando $3$ possibilidades por direção.
* **Domínio da célula atual ($c_{\text{atual}}$):** Restringe-se a $c_{\text{atual}} \in \{\text{vazio}, \text{lixo}\}$ ($2$ possibilidades), visto que o estado inicial $s_{\text{start}} = (0,0)$ é garantidamente livre de parede e o robô não pode ocupar uma célula de parede $(-1)$.

Pelo princípio fundamental da contagem, a cardinalidade do espaço de estados é:

$$|\mathcal{S}| = 2 \times 3^4 = 2 \times 81 = 162 \text{ estados}$$

Considerando o conjunto de ações de cardinalidade $|\mathcal{A}| = 7$, o número total de entradas (parâmetros) armazenadas na tabela $\hat{Q}^*(s, a)$ (*Q-table*) é:

$$|\mathcal{S}| \times |\mathcal{A}| = 162 \times 7 = 1134 \text{ entradas}$$

#### Justificativa da Escolha:
1. **Observabilidade Parcial e Estado de Crença:** O ambiente global $50 \times 50$ é parcialmente observável. Marvin não possui acesso global a coordenadas cartesianas $(x, y)$, condicionando suas decisões estritamente aos dados sensoriais locais disponíveis no instante $t$.
2. **Propriedade de Markov:** Uma representação baseada puramente na posição absoluta $(x, y)$ violaria a propriedade de Markov $P(s', r \mid s, a)$, pois o estado do ambiente muda dinamicamente à medida que o lixo é coletado (transformando-se em espaço vazio permanentemente no episódio). Saber apenas que o robô está em $(3,4)$ não indica se ainda há lixo na célula. Para que o espaço de estados espaciais fosse Markoviano, seria exigida a inclusão da coordenada $(x, y)$ combinada com o mapeamento booleano de todas as 2500 células ($|\mathcal{S}| = 2500 \times 2^{2500}$), o que tornaria o aprendizado tabular intratável (*curse of dimensionality*).
3. **Generalização Eficiente:** A representação perceptual realiza agregação de estados (*state aggregation*). O aprendizado adquirido ao encontrar lixo a leste em uma região da grade transfere-se imediatamente para qualquer outra região idêntica no ambiente $50 \times 50$. Com apenas 1134 entradas e um orçamento de $500 \times 1000 = 500.000$ passos de treinamento, cada par $(s, a)$ é visitado repetidas vezes, assegurando a convergência estatística.

---

### (b) Conjunto de Ações $\mathcal{A}(s)$ e Independência de Estado

O conjunto de ações disponíveis para Marvin é idêntico em todas as células do ambiente:

$$\mathcal{A}(s) = \mathcal{A} = \{\text{norte}, \text{sul}, \text{leste}, \text{oeste}, \text{aleatória}, \text{parado}, \text{coletar}\}, \quad |\mathcal{A}| = 7$$

#### Explicação da Independência de $s$:
Na formulação de MDPs, as restrições físicas do ambiente (como paredes ou bordas) não eliminam dinamicamente as ações do conjunto $\mathcal{A}(s)$ a priori. Em vez disso, todas as 7 ações permanecem conceitualmente disponíveis em qualquer célula. Tentativas de travessia inválidas (colisão com paredes ou fronteiras) e coletas inválidas (tentar coletar espaço vazio) são tratadas diretamente pela dinâmica de transição (o robô permanece na célula) e pela função de recompensa (penalidades severas). Isso transfere ao agente a responsabilidade de **aprender** quais ações evitar em determinados contextos sensoriais.

---

### (c) Função de Recompensa $R(s, a, s')$

A recompensa imediata depende do estado perceptual atual $s$, da ação executada $a$ e, no caso da ação estocástica `aleatória`, do resultado efetivo da transição. Definindo $\text{colisão}(s, d)$ como verdadeira quando uma ação de movimento tenta transitar para uma direção $d$ ocupada por parede ou limite da grade:

$$R(s, a, s') = \begin{cases} 
+10, & \text{se } a = \text{coletar} \text{ e } c_{\text{atual}} = \text{lixo} \\
-1, & \text{se } a = \text{coletar} \text{ e } c_{\text{atual}} = \text{vazio} \\
-5, & \text{se } a \in \{\text{norte, sul, leste, oeste}\} \text{ e houver colisão na direção } a \\
-5, & \text{se } a = \text{aleatória} \text{ e a direção sorteada resultar em colisão} \\
0, & \text{caso contrário (movimentos válidos para espaço vazio/lixo ou } a = \text{parado)}
\end{cases}$$

---

### (d) Função de Transição $T(s, a, s')$ e Estocasticidade

* **Ações Determinísticas ($6$ ações):** Para norte, sul, leste, oeste, parado e coletar, o efeito no espaço físico subjacente é estritamente determinístico. A probabilidade de transição para o estado resultante $s_{\text{grid}}'$ é dada por:
  $$T(s_{\text{grid}}, a, s_{\text{grid}}') = \begin{cases} 1, & \text{se } s_{\text{grid}}' \text{ corresponde ao efeito físico determinístico de } a \\ 0, & \text{caso contrário} \end{cases}$$

* **Ação Estocástica ($1$ ação):** A ação `aleatória` move Marvin para uma das quatro direções cardeais com probabilidade uniforme $1/4 = 0,25$. Sendo $f(s, d)$ a função determinística de deslocamento na direção $d$, a probabilidade de transição é:
  $$T(s, \text{aleatória}, s') = \frac{1}{4} \sum_{d \in \{\text{N, S, L, O}\}} \mathbb{I}\big(f(s, d) = s'\big)$$

---

### (e) Escolha e Justificativa do Fator de Desconto $\gamma$

Adota-se o fator de desconto $\gamma = 0,9$.

* **Justificativa:** 
  1. **Evitar miopia ($\gamma = 0$):** Se $\gamma = 0$, o agente consideraria apenas a recompensa imediata. Como mover-se em direção a uma célula com lixo rende recompensa temporária $0$ (igual a ficar parado ou mover-se para o vazio), um agente míope falharia em aprender sequências de navegação direcionadas à coleta.
  2. **Estabilidade e Horizonte Efetivo ($\gamma = 1$):** Embora o episódio tenha horizonte fixo $H = 1000$ sem estado terminal absorvente, o uso de $\gamma = 1$ faria os retornos acumulados crescerem indefinidamente, aumentando a variância do algoritmo. O valor $\gamma = 0,9$ estabelece um horizonte efetivo balanceado de cerca de $\frac{1}{1-0,9} = 10$ passos, dando ao robô senso de planejamento de médio alcance e mantendo os valores da Q-table numéricamente estáveis.

---

### (f) Discussão sobre $\text{IsEnd}(s)$, Horizonte Fixo $H = 1000$ e a Equação (2)

Não existe estado terminal absorvente intrínseco neste problema ($\text{IsEnd}(s) = \text{Falso}$ para todo $s \in \mathcal{S}$).

* **Impacto na Equação de Atualização (Eq. 2):** 
  O término do episódio ocorre exclusivamente por esgotamento do horizonte temporal fixo $H = 1000$ imposto externamente pelo simulador, e não por uma condição intrínseca do estado perceptual. Como o estado perceptual $s$ não codifica o relógio de passos do episódio, **a Equação (2) é aplicada de forma idêntica em todos os passos, incluindo $t = 1000$**, preservando integralmente o termo de *bootstrapping* $\gamma \max_{a' \in \mathcal{A}(s')} \hat{Q}^*(s', a')$. Truncar ou zerar o *bootstrapping* no último passo criaria um viés artificial negativo para os estados visitados próximo ao fim do episódio, prejudicando o aprendizado da política estacionária.