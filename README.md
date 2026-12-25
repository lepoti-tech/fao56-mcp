# FAO-56 MCP

Servidor [MCP](https://modelcontextprotocol.io) que deixa o Claude consultar o FAO-56, o manual da FAO para calcular a
evapotranspiração das culturas, na segunda edição (2025). A pergunta vira uma busca por significado no texto do manual,
e a resposta são os trechos originais, em inglês. Ele não faz conta: traz o texto, e o cálculo é de quem perguntou.

| Ferramenta | O que faz |
|---|---|
| `query_fao56(question, top_k=5)` | Devolve os trechos mais parecidos com a pergunta, até 10 |
| `fao56_stats()` | Diz de que arquivo veio o índice, quantos trechos tem e qual é o modelo de busca |

## Ligar no Claude

O serviço é público e não pede senha.

- **Claude Code:**

  ```
  claude mcp add --transport sse --scope user fao-56 https://mcp.lepoti.tech/fao-56/sse
  ```

- **claude.ai:** adicione um conector personalizado (*custom connector*) com o endereço
  `https://mcp.lepoti.tech/fao-56/sse`, sem login.

## Rodar na sua máquina

Com Docker (a imagem ocupa cerca de 10 GB, quase tudo do PyTorch):

```
docker compose up --build
```

O endereço passa a ser `http://127.0.0.1:8003/fao-56/sse`.

Sem Docker, com Python 3.12 ou mais novo (no Mac, o do Homebrew: o do sistema não carrega extensões do SQLite):

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
claude mcp add fao-56-local -- "$PWD/.venv/bin/python" "$PWD/server.py"
```

## Como o índice foi feito

O `fao56.db` já vem pronto no repositório. Para refazer, baixe o PDF pelo link da [fonte](#fonte-e-licença) e rode:

```
.venv/bin/python index.py fao-56.pdf
```

O `index.py` extrai o texto com o pdfplumber, corta em trechos de mais ou menos uma página (são 426), calcula um vetor
para cada um com o modelo `all-MiniLM-L6-v2` (roda no processador, sem chave de API) e grava tudo num SQLite com a
extensão sqlite-vec.

## Limites

- **Pergunte em inglês.** O modelo de busca foi treinado em inglês: a mesma pergunta em português traz outros trechos.
- **Pergunte curto.** Só os primeiros 256 tokens contam, perto de 1.000 caracteres.
- **Nem tudo aparece.** De cada página, a busca só compara o começo, também 256 tokens. Se não vier o que procura, peça
  mais trechos (`top_k` 10) ou pergunte de outro jeito.
- **Só texto.** As figuras ficam de fora, e tabela e fórmula saem como texto corrido, com os índices soltos (o "o" de
  ETo cai na linha de baixo). Número e fórmula, confira no PDF.
- **Sem garantia.** Com gente demais ao mesmo tempo, o servidor responde 503: tente de novo em instantes.

## Publicação

Todo push na `main` publica em produção pelo GitHub Actions, inclusive o merge de um PR: a imagem é refeita sobre a base
mais nova e o container é trocado, em uns 10 minutos. Para só atualizar a base, rode o workflow **Deploy** à mão.
Para conferir, `curl -sN -m 5 https://mcp.lepoti.tech/fao-56/sse` tem que mostrar `event: endpoint`.

## Fonte e licença

Pereira, L.S., Allen, R.G., Paredes, P., López-Urrea, R., Raes, D., Smith, M., Kilic, A. & Salman, M. 2025. *Crop
evapotranspiration - Guidelines for computing crop water requirements. Second edition, revised 2025.* FAO Irrigation and
Drainage Paper, No.56 Rev.1. Rome, FAO. https://doi.org/10.4060/cd6621en

© FAO, 2025, sob a licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en). O `fao56.db` é uma
adaptação da obra: o texto extraído do PDF e cortado em trechos. A licença não cobre tabelas e figuras de terceiros que a
obra reproduz. Este projeto não tem ligação com a FAO nem o endosso dela. O aviso que a licença pede:

> This adaptation was not created by the Food and Agriculture Organization of the United Nations (FAO). FAO is not
> responsible for the content or accuracy of this adaptation. The original English edition shall be the authoritative
> edition.
