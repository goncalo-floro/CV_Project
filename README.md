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

room = load_dxf("files/sala_simples.dxf")
print(room.area_m2, room.bounds)
```
