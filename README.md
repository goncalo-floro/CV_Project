# Interior Design Simulator

Simulador de interiores com medidas reais, entrada de divisões e planeamento de iluminação.

## Como correr

Requer Python 3 e uma placa gráfica com OpenGL 3.3. Dependências
(`requirements.txt`): Pygame (janela, eventos e interface 2D), ModernGL
(desenho 3D na GPU), NumPy e PyGLM (matemática vetorial e matrizes), ezdxf
(leitura de DXF do AutoCAD), Trimesh (modelos glTF) e Pillow (texturas).

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\main.py
```

**Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/main.py
```

## Organização

```text
CV_Project/
├── presentations/  # Apresentação do projeto
├── files/          # Exemplos de entrada
├── models/         # Modelos 3D (glTF), uma pasta por pack/objeto
│   ├── catalog.json      # Objetos que aparecem na barra lateral
│   ├── luminaires.json   # Luminárias da barra lateral (lm, K, teto / chão, modelo)
│   └── luminaires/       # Modelos das luminárias (.blend + .glb)
├── src/
│   ├── main.py     # Ponto de entrada da aplicação
│   ├── room_input/
│   │   ├── dxf.py        # Leitura DXF (ezdxf) e conversão para metros
│   │   ├── geometry.py   # Ordenação e validação das paredes e aberturas
│   │   ├── models.py     # Wall, InteriorWall, Opening e RoomPlan
│   │   └── errors.py     # Erros de importação
│   ├── scene/
│   │   ├── catalog.py    # Leitura do catálogo e dos modelos glTF (Trimesh)
│   │   ├── doors.py      # Portas interiores, abertas e fechadas na primeira pessoa
│   │   ├── furniture.py  # Móveis colocados e caixas de colisão
│   │   ├── luminaires.py # Luzes colocadas (teto, chão, num móvel) e regras
│   │   ├── luminaire_models.py # Modelos 3D das luminárias
│   │   └── sun.py        # Posição do sol: hora, lado e inclinação
│   ├── rendering/
│   │   ├── pipeline.py         # Pipeline da primeira pessoa
│   │   ├── shadows/            # Shadow maps (spot, pontual em atlas 3×2, sol, PCF)
│   │   ├── gbuffer/            # G-buffer: texturas, shaders e vista de depuração
│   │   ├── gpu_scene.py        # Sala e mobília na GPU
│   │   ├── polygon.py          # Triângulos da planta (chão e teto)
│   │   ├── shadow_pass.py      # Fase "Shadow maps"
│   │   ├── gbuffer_pass.py     # Fase "G-buffer"
│   │   ├── material.py         # Material PBR (glTF metallic-roughness)
│   │   ├── textures.py         # Texturas dos modelos na GPU (com cache)
│   │   ├── photometry.py       # lm -> candela e lux de cada luz (partilhado)
│   │   ├── luminaire_pass.py   # Modelos das luminárias no G-buffer
│   │   ├── luminaire_casters.py# Sombra das luminárias ao sol
│   │   ├── lux_map.py          # Fase "Lux map": iluminância no plano de trabalho
│   │   ├── indirect_light.py   # Estimativa da luz refletida (lux)
│   │   ├── daylight.py         # Sol e céu: lux, cor e exposição
│   │   ├── direct_light_pass.py# Luz direta provisória (fora da pipeline)
│   │   └── scene_lights.py     # Luminárias -> luzes do renderer
│   └── ui/
│       ├── application.py      # Ciclo e eventos da aplicação
│       ├── camera.py           # Órbita, zoom; matrizes de vista/projeção (PyGLM)
│       ├── file_dialog.py      # Seletor de ficheiros
│       ├── first_person.py     # Câmara em primeira pessoa, andar e colisões
│       ├── furniture_editor.py # Colocar, selecionar, mover, rodar e apagar móveis
│       ├── gl_view.py          # Desenho 3D com ModernGL (sala, móveis, interface)
│       ├── lux_legend.py       # Legenda do mapa de lux
│       ├── main_window.py      # Janela e controlos
│       ├── pipeline_panel.py   # Painel com as fases da pipeline
│       ├── room_view.py        # Geometria da sala (faces, aberturas) e seleção com o rato
│       ├── sidebar.py          # Barra lateral com o catálogo
│       ├── sun_gizmo.py        # Percurso do sol arrastável (editor)
│       ├── sun_panel.py        # Relógio e mini-planta (primeira pessoa)
│       └── theme.py            # Aspeto da interface: cores, fontes, escala, botões e ícones
├── requirements.txt
├── CREDITS.md      # Autores e licenças dos modelos/texturas externos
└── README.md
```

## Room input

```python
from src.room_input import load_dxf

room = load_dxf("files/sala_complexa.dxf")
print(room.area_m2, room.bounds, room.wall_height)
for opening in room.openings:
    print(opening.kind, opening.wall_index, opening.start, opening.end)
```

### Convenções do DXF

As entidades podem ser `LINE` ou `LWPOLYLINE` (só troços retos); os outros
layers são ignorados e os nomes dos layers não distinguem maiúsculas. As
unidades vêm de `$INSUNITS` (mm, cm, m, polegadas, ...) e **tudo é convertido
para metros** ao carregar.

Sistema de coordenadas do programa: 1 unidade = 1 metro, X/Y no plano do chão
(mesma origem do DXF), Z para cima e chão em z = 0. Os objetos a colocar na
sala têm de usar a mesma escala; modelos glTF (Y para cima) precisam de uma
rotação de +90° em torno de X.

| Layer     | Conteúdo | Elevação (código 30) | Espessura (código 39) |
|-----------|----------|----------------------|-----------------------|
| `WALLS`   | Contorno fechado do chão (uma polilinha fechada ou linhas soltas; qualquer polígono simples) | cota do chão | pé-direito (omissão: 2.70 m) |
| `INTERIOR_WALLS` | Opcional: paredes interiores (divisórias), um troço por parede reta, desenhado pelo **eixo** da parede | — | — |
| `WINDOWS` | Um troço por janela, desenhado sobre a parede | altura do peitoril | altura da janela |
| `DOORS`   | Um troço por porta, desenhado sobre a parede | altura da soleira | altura da porta |

As linhas de `WALLS` são a **face interior** das paredes (por isso a área e as
dimensões são as do espaço útil); a espessura cresce para fora, com cantos em
esquadria. A espessura lê-se da variável de cabeçalho `$USERR1` (comando
`USERR1` do AutoCAD, nas unidades do desenho); se não existir ou for 0, usa-se
0.20 m. Também pode ser forçada com `load_dxf(..., wall_thickness=0.15)`.

As paredes de `INTERIOR_WALLS` dividem o piso em divisões: têm a altura das
paredes exteriores e metade da espessura para cada lado do eixo. A espessura
é a largura constante da polilinha (código 43, ou seja, a polilinha desenhada
tão larga como a parede); em `LINE` e polilinhas sem largura vem de `$USERR2`
(nas unidades do desenho) ou, se não existir, 0.10 m. Uma parede interior pode
acabar dentro de uma parede exterior (é cortada pela face interior), mas não
pode atravessá-la. As portas e janelas desenhadas sobre o eixo de uma parede
interior (dentro da sua espessura) ficam nessa parede. Na vista de cima, as
paredes interiores são cortadas a 0.30 m junto com as exteriores (`C`); a
pessoa só as atravessa pelas portas e os móveis não podem ficar em cima delas.

Linhas de portas/janelas desenhadas no chão sem espessura usam os valores
por omissão: portas 0.00–2.10 m, janelas 0.90–2.10 m. Cada abertura tem de
estar sobre uma única parede (tolerância de 1 cm), caber no pé-direito e não
se sobrepor a outra abertura da mesma parede (nem entrar no canto de uma
parede côncava, onde a face exterior é mais curta).

### Erros e avisos

Só impedem o carregamento os problemas que não deixam haver sala: ficheiro
ilegível, sem unidades, ou paredes que não formam um contorno fechado e simples.
Tudo o resto é **aviso**: o elemento com problema é ignorado (ou corrigido) e o
resto da sala é carregado.

## Mobiliário

A barra lateral mostra os objetos de [models/catalog.json](models/catalog.json).

| Ação | Como |
|------|------|
| Colocar | Arrastar um cartão da barra lateral para a sala |
| Selecionar | Clicar no móvel (caixa amarela); clicar noutro móvel seleciona esse |
| Mover | Arrastar o móvel selecionado |
| Rodar | `Q` / `E`: 15° por toque, continua a rodar com a tecla carregada; ângulos onde o móvel colidiria são saltados |
| Apagar | `Delete`, ou o botão "Apagar" |
| Desselecionar | Clicar num sítio vazio |
| Cortar paredes | `C` alterna as paredes viradas para a câmara entre 0.30 m e a altura total |
| Esconder / mostrar a barra lateral | `Tab`, ou o último botão do topo (começa escondida em janelas estreitas) |
| Sol | Botão "Sol" ou `S` (ver [Sol](#sol)) |
| Mapa de lux | Botão "Mapa de lux" ou `L` (ver [Mapa de lux](#mapa-de-lux)) |

Cada móvel tem uma **caixa de colisão**: a caixa envolvente do modelo, rodada
com ele. Enquanto se arrasta, o móvel fica **verde** se pode ficar ali e
**vermelho** se não pode. Nesse caso, ao largar, um móvel novo é descartado e
um móvel que estava a ser movido volta ao sítio. Um móvel tem de ficar dentro
do contorno da sala, sem sobrepor outro móvel nem a área de abertura de uma
porta. Encostar é permitido.

## Primeira pessoa

A pessoa aparece no editor como um **círculo amarelo** (com um traço para onde
está virada). Arrasta-se como um móvel, mas não se seleciona, roda nem apaga.
Tem caixa de colisão: os móveis não podem ficar em cima dela e ela não pode ir
para cima deles (fica vermelha). Ao carregar uma sala, é posta num sítio livre
de onde se vê a maior parte da sala.

O botão **Primeira pessoa** põe-nos nessa posição, à altura dos olhos
(1.60 m), com perspetiva; **Voltar** regressa ao editor, com o círculo onde a pessoa parou.

| Ação | Como |
|------|------|
| Andar | `W` `A` `S` `D` ou setas (`Shift` para correr) |
| Olhar à volta | Mexer o rato (fica preso à janela) |
| Soltar o rato | `Esc` (para usar os botões e o painel da pipeline) |
| Prender o rato outra vez | Clicar na vista |
| Mudar a hora do sol | `Q` / `E`: 15 minutos por toque, continua com a tecla carregada (ver [Sol](#sol)) |
| Ligar / desligar uma luz | Clicar nela (com o rato preso, a mira do centro) |
| Abrir / fechar uma porta interior | Clicar nela, da mesma maneira e a qualquer distância |
| Esconder / mostrar o painel da pipeline | `Tab`; se não couber na janela, a roda do rato percorre-o |
| Ecrã inteiro, só com a vista | `F`, ou o botão no topo; `Esc` para sair |
| Mudar a vista do G-buffer | `G` (Albedo → Normal → Posição → Profundidade → Material) |

O corpo é um círculo de 25 cm de raio: não atravessa paredes nem móveis e
desliza ao longo deles.

As portas são desenhadas com as medidas do DXF (aro, folha e puxador) e fazem
sombra. As exteriores estão fechadas, porque não se pode sair da casa. As
interiores começam fechadas e ficam como a pessoa as deixar, para se ver a luz que
passa de uma sala para a outra ([src/scene/doors.py](src/scene/doors.py)). Abrem só para
o lado do arco desenhado na planta, a zona onde não se podem pôr móveis. A folha não
atravessa a pessoa: se lhe tocar, espera que ela se desvie. No editor e no mapa de lux
estão todas abertas.

Pelas janelas vê-se um relvado que continua para lá da planta e se esbate no céu. A cor
acompanha a hora, a casa faz-lhe sombra e à noite recebe a luz das lâmpadas que sai pelas
janelas. É só imagem: não faz sombra nem conta para o mapa de lux.

Em cada frame corre a pipeline de [src/rendering/pipeline.py](src/rendering/pipeline.py)
(Shadow maps → G-buffer → Luminárias → PBR shading → Blending). O mapa de lux não faz
parte desta pipeline: só serve no editor. Com a fase PBR desligada, a imagem da vista é
uma das texturas do G-buffer (ver [G-buffer](#g-buffer)), escolhida com `G`. A janela é uma janela OpenGL e cada fase recebe o contexto ModernGL
em `Frame.context`; quando a pipeline devolve uma `moderngl.Texture`, é essa imagem
que aparece na vista. Se não devolver nenhuma (por exemplo, com o G-buffer
desligado), a vista mostra a pré-visualização feita com ModernGL
([src/ui/gl_view.py](src/ui/gl_view.py)).

O painel à direita lista as fases e o estado de cada uma (tempo do último frame,
ou o erro a vermelho se a fase falhou); a linha do G-buffer diz também que textura
está a ser mostrada. Clicar numa fase liga-a ou desliga-a (uma fase desligada é
saltada e a seguinte recebe o resultado da anterior).

## Sol

No **editor**, o botão "Sol" (ou `S`) mostra o percurso do sol por cima da casa. Arrastar o
**sol** muda a inclinação (a altura ao meio-dia: baixo como no inverno, alto como no verão);
arrastar a **bola branca** do anel muda a direção de onde vem.

Na **primeira pessoa**, `Q` / `E` mudam a hora (de 15 em 15 minutos), e a caixa no canto mostra o relógio, a
mini-planta com o lado do sol e a luz natural média (em ecrã inteiro a caixa esconde-se, mas
as teclas continuam a funcionar). A luz entra pelas janelas, com sombras, e à noite ficam só
as lâmpadas.

O mapa de lux do editor não conta o sol. Fórmulas e limites:
[docs/sol/README.md](docs/sol/README.md).

## Luminárias

Por baixo da mobília, a barra lateral tem as luminárias de
[models/luminaires.json](models/luminaires.json): Downlight (spot de teto), Luz de teto
(pontual), Candeeiro de pé (pontual) e Foco de leitura (spot).

Cada uma tem um modelo 3D simples, feito no Blender para o projeto
(`models/luminaires/`: o `.blend` e o `.glb` exportado, que é o que o programa lê). O
modelo tem até três grupos: `head` (a origem é o ponto da luz), `base` (assenta no chão ou
no móvel) e `pole` (de z = 0 a 1, esticado até à altura da luz). Os materiais emissivos
brilham na cor da luz. Os modelos **não tapam a luz das lâmpadas** (um candeeiro
taparia a sua própria luz), por isso essas sombras e o mapa de lux são iguais com e sem
eles. Só fazem sombra ao **sol**, ligados ou desligados. Sem ficheiro
de modelo, a luz aparece no editor como um losango.

| Ação | Como |
|------|------|
| Colocar | Arrastar um cartão para a sala. As de teto ficam a 2 cm do teto; as outras ficam no chão ou, largadas em cima de um móvel, **presas a ele** (acompanham-no e são apagadas com ele) |
| Selecionar / mover / apagar | Como os móveis (clicar na luz, arrastar, `Delete`) |
| Rodar | `Q` / `E`: o candeeiro roda à volta da luz, que não sai do sítio (as de teto são redondas e não rodam). Em cima de um móvel, o pé fica virado para o centro até ser rodado à mão |
| Ligar / desligar | Interruptor "Luz" no painel da seleção (por cima do fluxo), ou clicar outra vez na luz já selecionada. Na primeira pessoa, apontar a mira do centro a uma luz e clicar |
| Todas de uma vez | Botão "Desligar todas as luzes" / "Ligar todas as luzes" no fundo da barra lateral, no editor e na primeira pessoa |
| Editar | No painel da seleção: fluxo (lm), cor (K) e altura, com `-` / `+` |

Os spots mostram no chão o círculo da zona bem iluminada. Uma luz não pode ficar dentro
de uma parede nem em cima de outra luz; o pé de um candeeiro de pé não pode tocar em
portas, móveis ou na pessoa. Na primeira pessoa, cada luminária tem o seu shadow map
(até 16 spots e 16 pontuais com sombra; o painel avisa quando uma luz fica sem); a imagem
iluminada vem com a fase PBR.
Detalhes e fotometria: [docs/luminarias/README.md](docs/luminarias/README.md).

Uma luz desligada não conta para a imagem, para as sombras (nem para o limite delas) nem
para o mapa de lux, mas guarda o fluxo e a cor. Com todas desligadas, a primeira pessoa
mostra a sala quase às escuras (10 lx, só na imagem), para se encontrarem as luzes.

## Mapa de lux

O botão **Mapa de lux** (ou `L`) no editor pinta cada superfície (chão, móveis, paredes)
com a cor da **iluminância** (lux) que lá chega, com as sombras: a sombra de uma mesa
aparece no chão e o tampo aparece iluminado. 0 lx (nenhuma luz) é preto; até 100 lx há cinco
bandas escuras (do quase-preto < 5 lx ao violeta, com limites em 5, 10, 25 e 50 lx); daí para cima são as cores do slide 3: verde-água,
verde, laranja-claro, laranja e vermelho ≥ 500 lx (o alvo da EN 12464-1 para ler e escrever).

A legenda, no canto da vista, dá os números do **plano de trabalho** (0,80 m, logo acima
das mesas, numa grelha de 25 cm): a média (Em), o mínimo, o máximo, a uniformidade
U0 = Emín/Em (a norma pede ≥ 0,6) e a percentagem da sala com ≥ 500 lx; os botões −/+ sobem
e descem o plano. O mapa conta as sombras (móveis e paredes) e soma uma **estimativa da luz
refletida** pelas paredes, igual em toda a sala, com as refletâncias reais das superfícies
(ver [docs/lux/README.md](docs/lux/README.md), secções 9 e 10). As luzes de teto pontuais emitem só
para baixo (lambertianas). Atualiza-se ao largar um móvel ou uma luz e ao mudar os
lúmens.

Calcula-se na GPU, com as mesmas funções de sombra e a mesma fotometria da imagem, pela
`LuxMapPass` (`src/rendering/lux_map.py`), que o editor corre com a fase de sombras (não
corre na vista em primeira pessoa). Detalhes:
[docs/lux/README.md](docs/lux/README.md).

## Sombras

Módulo `src/rendering/shadows/`: shadow maps para spots (perspetiva) e luzes pontuais
(6 faces, 3×2), com PCF. Não depende de pygame nem da UI: recebe um `moderngl.Context`.

### Na aplicação (pipeline da primeira pessoa)

As sombras já estão na pipeline (`rendering/pipeline.py`):

1. **Shadow maps** (`rendering/shadow_pass.py`): constrói a sala e a mobília na GPU a
   partir do `Frame` (`GpuScene`, com paredes interiores, portas e janelas) e mantém um
   shadow map por luminária, refeito só quando algo muda.
2. **G-buffer** (`rendering/gbuffer_pass.py`): usa a mesma `GpuScene`, por isso o que
   for iluminado é exatamente o que faz sombra (ver [G-buffer](#g-buffer)).

A fase "Shadow maps" lê `frame.lights`: as luminárias da sala, convertidas por
`rendering/scene_lights.py` em `shadows.SpotLight` / `shadows.PointLight`. Sem
luminárias não faz nada.

A fase provisória **Luz direta** (`rendering/direct_light_pass.py`), que desenhava a sala
iluminada com as sombras antes de haver G-buffer, continua no código mas já não faz parte
da pipeline; o PBR (em desenvolvimento noutro ramo) toma o seu lugar.

### Do lado Python

```python
from rendering import shadows
from rendering.gpu_scene import GpuScene

gpu_scene = GpuScene(ctx, room)
system = shadows.ShadowSystem(ctx)          # ou ShadowMapPass(ctx) na pipeline

lights = [
    shadows.SpotLight(position=glm.vec3(2, 1.5, 2.6), direction=glm.vec3(0, 0, -1)),
    shadows.PointLight(position=glm.vec3(3, 2, 1.5)),
]

# em cada frame (só redesenha o que mudou)
gpu_scene.sync_furniture(layout.items)
system.update(lights, gpu_scene.shadow_casters(), gpu_scene.version)

# antes de desenhar com o shader de iluminação
ctx.screen.use()
system.bind(program, pcf_radius=1)
slot = system.slot_of(0)                    # enviar ao shader, por luz (-1 = sem sombra)
```

### Do lado do shader (GLSL 330)

```python
fragment_source = "#version 330 core\n" + shadows.glsl_system_library() + my_shader_body
```

```glsl
float visibility = spot_visibility(slot, world_pos, normal);    // luzes SpotLight
float visibility = point_visibility(slot, world_pos, normal);   // luzes PointLight
// visibility está entre 0 e 1 e multiplica apenas a luz DIRETA dessa luminária
```

### Regras

- Até **16 spots** e **16 pontuais** com sombra; as restantes iluminam sem sombra, ou seja,
  **atravessam paredes e portas**. Os mapas de cada tipo partilham uma textura (`atlas.py`).
- Unidades de textura **8 a 10** ficam reservadas para os shadow maps.
- Mundo em metros, Z para cima; `normal` e `world_pos` em coordenadas do mundo.
- Objetos próprios: basta cumprirem `shadows.ShadowCaster` (`positions`, `indices`,
  `model`). Se mudarem, o número passado em `casters_version` tem de mudar.
- Matrizes enviadas à mão para o GLSL: usar `m.to_bytes()`, nunca `bytes(m)`.

## G-buffer

Módulo `src/rendering/gbuffer/` (mesma organização que `shadows/`: sem pygame nem UI,
recebe um `moderngl.Context`) e fase `src/rendering/gbuffer_pass.py`.

Num renderizador *deferred*, a cena é desenhada uma vez a partir da câmara, mas em vez
da cor final guarda-se, por pixel, o que a iluminação vai precisar. A fase PBR lê
depois estas texturas e calcula a luz pixel a pixel.

| Textura | Formato | Conteúdo |
|---------|---------|----------|
| `albedo` | RGBA8 | rgb = cor base (linear); a = 1 onde há geometria |
| `normal` | RGBA16F | xyz = normal no mundo (com o *normal map* aplicado) |
| `position` | RGBA32F | xyz = posição no mundo, em metros |
| `material` | RGBA8 | r = metálico, g = rugosidade, b = oclusão |
| `depth` | profundidade 24 bits | profundidade da câmara |

O que é desenhado: as paredes, o chão e o teto da `GpuScene` (cada um com um
`Material`: não metálico, rugosidade 0.85) e a mobília. As partes transparentes (vidro
das janelas e tampos de vidro) ficam de fora: transparência não cabe num G-buffer.
A mobília usa as malhas glTF completas (não simplificadas), com as texturas PBR de cada
material (cor, metálico/rugosidade, normal, oclusão), colocadas exatamente como a malha
simplificada do editor (`FurnitureModel.origin_offset`). Cada ficheiro glTF é lido uma só
vez e partilhado com o catálogo. As sombras continuam a usar a malha simplificada; se o
ficheiro de um modelo não puder ser lido, o G-buffer também usa essa.

**Vista de depuração** (`gbuffer/debug_view.py`): enquanto não há PBR, a pipeline
mostra uma das texturas, e `G` passa à seguinte:

| Vista | O que se vê |
|-------|-------------|
| Albedo | Cor base, sem luz |
| Normal | Direção da superfície: x vermelho, y verde, z (cima) azul; o chão fica azul-violeta |
| Posição | Uma faixa de cor por metro (`fract` da posição) |
| Profundidade | Distância à câmara: branco perto, preto a 12 m ou mais |
| Material | Metálico a vermelho, rugosidade a verde, oclusão a azul |

Regras para quem ler o G-buffer (fase PBR):

- `gbuffer.bind_textures(start_unit)` liga albedo, normal, position, material e depth a
  unidades seguidas; não usar as unidades **8 a 14** (shadow maps).
- `albedo.a < 0.5` quer dizer "sem geometria" (fundo).
- `gbuffer.near` / `gbuffer.far` são os planos da câmara do último frame (para passar a
  profundidade a metros).
- Texturas de 8 bits em ModernGL: `dtype="f1"` (normalizada). `"u1"` é um formato
  **inteiro**, onde um shader não consegue escrever cores.
