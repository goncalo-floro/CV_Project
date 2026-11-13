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
├── src/
│   ├── main.py     # Entrada e ciclo principal da aplicação
│   ├── room_input/ # Entrada de divisões (DXF e JSON)
│   ├── scene/      # Modelo e geometria da divisão
│   ├── rendering/  # Renderização e iluminação
│   └── ui/         # Interface
├── requirements.txt
└── README.md
```
