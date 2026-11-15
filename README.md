# Interior Design Simulator

Simulador de interiores com medidas reais, entrada de divisões e planeamento de iluminação.

## Como correr

Requer Python 3 e Pygame.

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
├── src/
│   ├── main.py     # Ponto de entrada da aplicação
│   ├── room_input/
│   │   ├── dxf.py        # Carregamento e conversão DXF
│   │   ├── dxf_format.py # Leitura de secções e entidades DXF
│   │   ├── geometry.py   # Ordenação e validação das paredes
│   │   ├── models.py     # Wall e RoomPlan
│   │   └── errors.py     # Erros de importação
│   ├── scene/      # Modelo e geometria da divisão
│   ├── rendering/  # Renderização e iluminação
│   └── ui/
│       ├── application.py # Ciclo e eventos da aplicação
│       ├── camera.py      # Órbita, zoom e projeção 3D
│       ├── file_dialog.py # Seletor de ficheiros
│       ├── main_window.py # Janela e controlos
│       └── room_view.py   # Desenho da sala
├── requirements.txt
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

Todas as entidades são `LINE`; as unidades vêm de `$INSUNITS` (mm, cm, m, ...).

| Layer     | Conteúdo | Elevação (código 30) | Espessura (código 39) |
|-----------|----------|----------------------|-----------------------|
| `WALLS`   | Contorno fechado do chão (qualquer polígono simples, não só retângulos) | cota do chão | pé-direito (omissão: 2.70 m) |
| `WINDOWS` | Uma linha por janela, desenhada sobre a parede | altura do peitoril | altura da janela |
| `DOORS`   | Uma linha por porta, desenhada sobre a parede | altura da soleira | altura da porta |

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
