# Este fork

Graphify oficial 0.9.137 com suporte melhor a Dart e respostas mais curtas em
`query`, `affected` e `explain`. Versão `0.9.137+dart.4`, licença Apache-2.0, a
mesma do [projeto oficial](https://github.com/Graphify-Labs/graphify).

## O que muda

**Dart**

- Com o extra `dart`, os arquivos passam por tree-sitter (`extractors/dart_ts.py`).
  Sem ele, valem as regras de regex (`extractors/dart.py`), também corrigidas, e
  um aviso diz isso.
- Uma segunda etapa (`dart_resolution.py`) liga cada uso à declaração, seguindo
  imports, exports, `show`/`hide`, prefixos, `part`, herança, extensões e o tipo
  de quem recebe a chamada. Um uso vira ligação, não uma cópia do nó.
- Uso de membro cujo receptor ficou sem tipo não some: fica guardado no nó do
  arquivo, com o nome do membro e a linha.
- Comentários `///` entram no grafo e na busca.
- `Foo._()` não toma mais o lugar do nó do arquivo.
- Arquivo com erro de sintaxe que perde declarações aparece no aviso, com a linha.
- Com o extra, deixam de ser nós: rotas escritas como texto, pacotes externos,
  anotações externas e campos comuns sem documentação.

**Consultas (todas as linguagens)**

- `query` casa as palavras dentro dos identificadores, mostra no máximo 3 nós por
  arquivo e usa 1000 tokens por padrão (eram 2000; `--budget` muda).
- `affected` mostra uma linha por arquivo, até 60 dos que usam o próprio nó. Quem
  só usa um membro dele e quem é atingido de forma indireta aparece contado à parte.
- `affected` e `explain` de um membro Dart mostram em "May use it (receiver type not
  found)" os arquivos que podem usá-lo, com a linha e o total. Quem usa uma
  sobrescrita dele também aparece à parte. "No affected nodes found" só sai quando
  não há ligação, candidato nem aviso.
- A resposta avisa quando o membro sobrescreve algo de fora do projeto, quando é um
  construtor com o nome de um campo e quando o nome pedido pode ser um campo sem nó.
- `explain` e a ferramenta `get_neighbors` do MCP juntam por arquivo quando há
  mais de 5 ligações.
- Os totais são sempre os reais. `affected --all` (no MCP, `all: true`) lista todos
  os usos diretos, uma linha por arquivo; `--depth 2` acrescenta os indiretos e
  `--nodes` volta à resposta de uma linha por nó.
- Nome ambíguo lista as opções com arquivo e linha.

**Atualização**

- Mudar um `.dart` ou o `pubspec.yaml` refaz as ligações de todos os arquivos Dart
  a partir do cache, e o grafo sai igual ao montado do zero.
- Trocar de versão, ou ligar e desligar o extra, refaz o grafo na próxima
  atualização, sem `--force`.

## Limites

- "May use it" reúne usos do mesmo nome, e a maioria costuma ser de outro tipo.
  Confira a linha antes de contar com ela.
- Uso escrito com operador (`a + b`, `a == b`) não vira ligação nem candidato. A
  resposta de um `operator` avisa isso.
- Campo comum sem documentação não vira nó. Quem só lê esse campo, sem citar a
  classe, não aparece em `affected`. O caminho é o `grep`, e a resposta diz isso.
- Chamada feita pelo tipo externo (`Repo` de um pacote) não aparece no membro do
  projeto que o sobrescreve. A resposta avisa.
- Membro de extensão só vira ligação quando o tipo do receptor é o estendido. Com
  receptor externo ou `dynamic`, é candidato.
- Atalho com ponto (`final Cor c = .nova()`) e extensão sobre `Type` (`(Foo).nome()`)
  não viram ligação nem candidato, e não há aviso.
- Dois membros que chamam um ao outro dividem uma ligação no grafo agrupado, e um
  dos sentidos pode faltar.
- Sem o extra, o nome do pacote fica em memória: num processo longo (`watch`,
  MCP), renomear o pacote no `pubspec.yaml` só vale depois de reiniciar.
- Com dois pacotes de mesmo nome, o import `package:` feito por um terceiro pacote
  fica sem ligação, porque não dá para saber qual é o certo.

## Instalar

O `uv tool install` não lê o `uv.lock`. Exporte as versões dele e passe como
restrição, no commit já testado:

```bash
SHA=7c5b1e7601108fc50da9535fc54f453af4e5c123
git clone https://github.com/rod-moraes/graphify.git graphify-fork
git -C graphify-fork checkout "$SHA"
uv export --project graphify-fork --frozen --no-dev --no-emit-project --no-hashes \
  --extra dart --extra mcp --output-file graphify-constraints.txt
uv tool install --constraints graphify-constraints.txt \
  "graphifyy[dart,mcp] @ git+https://github.com/rod-moraes/graphify@$SHA"
```

`mcp` é o que o servidor `graphify-mcp` precisa para subir. Se o oficial já
estiver instalado, acrescente `--force` ao último comando: ele é trocado.

O PyPI só tem o pacote oficial. Os plugins (`.claude-plugin`, `.codex-plugin`,
`hooks/hooks.json`) continuam apontando para ele, não para este fork.

## Atualizar a partir do oficial

```bash
git remote add upstream https://github.com/Graphify-Labs/graphify.git   # só na primeira vez
git remote set-url --push upstream no_push
git fetch upstream v8
git merge upstream/v8
```

1. Nunca repita uma versão: o cache de extração é separado por ela. Se a versão
   oficial mudou, comece em `+dart.1`. Se é a mesma, ou se só o extrator mudou, some
   1 ao número atual. Troque em `pyproject.toml` e rode `uv lock`.
2. Rode `python scripts/sync_plugin_manifests.py`, `ruff check graphify tests` e `pytest`.
3. Depois do commit do código, troque o `SHA` da instalação, em outro commit.
