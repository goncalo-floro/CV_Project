# Interior Design Simulator

Simulador de interiores com medidas reais, entrada de divisões e planeamento de iluminação.

## Como correr

Requer Python 3. Dependências (`requirements.txt`): Pygame (janela), NumPy e
PyGLM (matemática vetorial e matrizes), ezdxf (leitura de DXF do AutoCAD),
Trimesh (modelos glTF) e Pillow (texturas).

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
│   └── catalog.json      # Objetos que aparecem na barra lateral
├── src/
│   ├── main.py     # Ponto de entrada da aplicação
│   ├── room_input/
│   │   ├── dxf.py        # Leitura DXF (ezdxf) e conversão para metros
│   │   ├── geometry.py   # Ordenação e validação das paredes e aberturas
│   │   ├── models.py     # Wall, Opening e RoomPlan
│   │   └── errors.py     # Erros de importação
│   ├── scene/
│   │   ├── catalog.py    # Leitura do catálogo e dos modelos glTF (Trimesh)
│   │   └── furniture.py  # Móveis colocados e caixas de colisão
│   ├── rendering/  # Renderização e iluminação
│   └── ui/
│       ├── application.py      # Ciclo e eventos da aplicação
│       ├── camera.py           # Órbita, zoom; matrizes de vista/projeção (PyGLM)
│       ├── file_dialog.py      # Seletor de ficheiros
│       ├── furniture_editor.py # Colocar, selecionar, mover, rodar e apagar móveis
│       ├── main_window.py      # Janela e controlos
│       ├── room_view.py        # Desenho da sala e dos móveis
│       └── sidebar.py          # Barra lateral com o catálogo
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
| `WINDOWS` | Um troço por janela, desenhado sobre a parede | altura do peitoril | altura da janela |
| `DOORS`   | Um troço por porta, desenhado sobre a parede | altura da soleira | altura da porta |

As linhas de `WALLS` são a **face interior** das paredes (por isso a área e as
dimensões são as do espaço útil); a espessura cresce para fora, com cantos em
esquadria. A espessura lê-se da variável de cabeçalho `$USERR1` (comando
`USERR1` do AutoCAD, nas unidades do desenho); se não existir ou for 0, usa-se
0.20 m. Também pode ser forçada com `load_dxf(..., wall_thickness=0.15)`.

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
| Selecionar | Clicar no móvel (caixa amarela) |
| Mover | Arrastar o móvel selecionado |
| Rodar | `Q` / `E` (15°); ângulos onde o móvel colidiria são saltados, por isso dá a volta completa |
| Apagar | `Delete`, ou o botão "Apagar" |
| Cancelar | `Esc` cancela o arrasto ou tira a seleção (para sair, botão "Sair") |
| Cortar paredes | `C` alterna as paredes viradas para a câmara entre 0.30 m e a altura total |

Cada móvel tem uma **caixa de colisão**: a caixa envolvente do modelo, rodada
com ele. Enquanto se arrasta, o móvel fica **verde** se pode ficar ali e
**vermelho** se não pode. Nesse caso, ao largar, um móvel novo é descartado e
um móvel que estava a ser movido volta ao sítio. Um móvel tem de ficar dentro
do contorno da sala, sem sobrepor outro móvel nem a área de abertura de uma
porta. Encostar é permitido.

### Acrescentar modelos

1. Pôr o pack numa pasta própria em `models/` (glTF/GLB, **em metros**).
2. Acrescentar uma entrada em `models/catalog.json` com `id`, `name`, `file`
   (relativo a `models/`) e, se o ficheiro tiver vários objetos, `node` (nome
   do nó do glTF; ficam incluídos os seus filhos).
3. Registar o autor e a licença em [CREDITS.md](CREDITS.md).

Ao carregar, o modelo passa de Y para cima (glTF) a Z para cima, fica centrado
na origem com a base em z = 0, recebe uma cor por triângulo amostrada da
textura e é simplificado (agrupamento de vértices numa grelha de 1.5 cm) para o
desenho em Pygame ser rápido. Os ficheiros originais, com todo o detalhe e as
texturas PBR, não são alterados.
