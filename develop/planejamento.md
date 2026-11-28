# Planejamento — pydaltoolboxdp (Deep ++)

Documento vivo: contém somente o que falta. O concluído vai para `historico.md`; a
correspondência R↔Python fica em `mapeamento.md`; o protocolo de validação, em `parity.md`.

## Pendente

- decidir se o próximo corte mantém `0.6.0` ou recebe versão `0.7.0`, revisar os diffs dos
  dois repositórios e, somente com autorização explícita, executar commit, push e release;
- depois da decisão de versão, repetir o checklist de release de `deploy.md` sobre os
  artefatos definitivos. A validação local atual não autoriza publicação.

## Regras permanentes

- Bug em qualquer lado: localizar nos dois; pedir confirmação antes de corrigir o R.
- Toda classe: teoria + `References:` + `Porting:` com fidelidade evidenciada.
- Mesma entrada/split/seed nos dois lados; “aproximado” exige evidência.
- PyTorch roda em CPU por padrão; CUDA é teste opcional, nunca requisito do CI.
- Mudanças em repositórios irmãos atualizam a memória ativa deles no mesmo marco.
- Sem upload PyPI, push ou release sem autorização explícita.
