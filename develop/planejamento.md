# Planejamento — pydaltoolboxdp (Deep ++)

Documento vivo: contém somente o que falta e as regras que valem para qualquer entrega. O
concluído vai para `historico.md`; a correspondência R↔Python fica em `parity.md`; o
protocolo de validação, em `parity.md` (derivando de `../../pydaltoolbox/develop/parity.md`);
e a autoridade de documentação/auditoria, em `documentation_authority.md`.

Não há itens de desenvolvimento pendentes: o marco `1.0.0`, os 7 modelos do roadmap
pós-`1.0.0`, o fechamento operacional (CI, matriz de compatibilidade e `R CMD check --as-cran`
dos 5 pacotes R) e a uniformização da paridade (**Fase C**, Perfil D) foram concluídos. Ver
`historico.md`. As seções abaixo registram o padrão de entrega de novos modelos e as regras
permanentes.

## Padrão de entrega — Expansão Deep ++ (1 método novo por release)

Regra de entrega: cada método novo corresponde a uma release menor dedicada no padrão
Boeing (`1.1.707`, `1.2.707`, ...), nasce em `pydaltoolboxdp` com adaptador fino
`reticulate` em `daltoolboxdp`, testes de contrato/qualidade em CPU, suporte a aprendizado
incremental (`incremental=True` quando aplicável), exemplos alinhados R↔Python, gate
`reticulate` a `1e-7` e `References:` completas na docstring da classe.

## Regras permanentes

- Bug em qualquer lado: localizar nos dois; pedir confirmação antes de corrigir o R.
- Toda classe: teoria + `References:` + `Porting:` com fidelidade evidenciada.
- Mesma entrada/split/seed nos dois lados; “aproximado” exige evidência.
- PyTorch roda em CPU por padrão; CUDA é teste opcional, nunca requisito do CI.
- Mudanças em repositórios irmãos atualizam a memória ativa deles no mesmo marco.
- Ritual de paridade committada (Fase F2): toda nova família nasce já com gate `<fam>_reticulate.R`, referência `<fam>_ref.json` e guarda R-free `tests/test_quality_<fam>.py` com `skipif`.
- **Autoridade de documentação:** seguir `documentation_authority.md` (docstrings, exemplos,
  badges dinâmicos sem versão fixa nem tabela de versões nos READMEs).
- **Versionamento conduzido pelo Python (Boeing):** `pydaltoolboxdp` lidera a sequência Boeing
  (sempre ao menos uma sequência à frente do R `daltoolboxdp`, salvo quando já adiante). A cada
  atualização do R no CRAN, o R sobe para igualar a versão Python vigente; o próximo avanço volta
  a iniciar no Python.
- Sem upload PyPI, push ou release sem autorização explícita.
