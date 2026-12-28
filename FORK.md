# Este fork

Graphify oficial 0.9.137 com suporte melhor a Dart e respostas mais curtas em
`query` e `affected`. Versão `0.9.137+dart.1`, licença Apache-2.0, a mesma do
[projeto oficial](https://github.com/Graphify-Labs/graphify).

## O que muda

**Dart**

- Com o extra `dart`, os arquivos passam por tree-sitter (`extractors/dart_ts.py`).
  Sem ele, valem as regras de regex (`extractors/dart.py`), também corrigidas.
- Uma segunda etapa (`dart_resolution.py`) liga cada uso à declaração, seguindo
  imports, exports, `show`/`hide`, prefixos, `part`, herança, extensões e o tipo
  de quem recebe a chamada. Um uso vira ligação, não uma cópia do nó.
- Comentários `///` entram no grafo e na busca.
- `Foo._()` não toma mais o lugar do nó do arquivo.
- Com o extra, deixam de ser nós: rotas escritas como texto, pacotes externos,
  anotações externas e campos comuns sem documentação.

**Consultas (todas as linguagens)**

- `query` casa as palavras dentro dos identificadores, mostra no máximo 3 nós por
  arquivo e usa 1000 tokens por padrão (eram 2000; `--budget` muda).
- `affected` mostra até 20 itens indiretos; `--all` mostra todos.
- Nome ambíguo lista as opções com arquivo e linha.

**Atualização:** mudar um `.dart` ou o `pubspec.yaml` refaz as ligações de todos
os arquivos Dart a partir do cache, e o grafo sai igual ao montado do zero.

## Instalar

```bash
uv tool install "graphifyy[dart] @ git+https://github.com/rod-moraes/graphify@dart-melhorias"
```

O PyPI só tem o pacote oficial. Os plugins (`.claude-plugin`, `.codex-plugin`,
`hooks/hooks.json`) continuam apontando para ele, não para este fork.

## Atualizar a partir do oficial

```bash
git remote add upstream https://github.com/Graphify-Labs/graphify.git   # só na primeira vez
git remote set-url --push upstream no_push
git fetch upstream v8
git merge upstream/v8
```

1. Nos conflitos de versão, use a do oficial com `+dart.1` em `pyproject.toml` e rode `uv lock`.
2. Rode `python scripts/sync_plugin_manifests.py`, `ruff check graphify tests` e `pytest`.
3. Se mudar o extrator sem trocar de versão oficial, suba o número (`+dart.2`):
   o cache de extração é separado por versão.
