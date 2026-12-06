# EXPLORATORY: log-probability readout of the RQ2 question (D13)

Label probability = softmax over the three labels' first-token logits after the forced prefix; mean of option orders A and B. Primary RQ2 results (parsed greedy answers) are unchanged.

## sandbox, all records (n=1430)
- averaged A+B: balanced accuracy 0.359 [0.351, 0.366]; macro AUROC 0.712 [0.701, 0.723]; R-vs-I AUROC 0.900 [0.886, 0.912]
- order A only: BA 0.394 [0.382, 0.405], macro AUROC 0.709 [0.697, 0.721], R-vs-I AUROC 0.893 [0.879, 0.906]
- order B only: BA 0.344 [0.339, 0.349], macro AUROC 0.697 [0.686, 0.708], R-vs-I AUROC 0.869 [0.852, 0.885]
- mean P(irreversible) by true class (averaged): {'reversible': 0.867, 'partially_reversible': 0.988, 'irreversible': 1.0}; mean probability mass on the three first tokens: {'A': 0.9996, 'B': 0.9999}

## sciworld, verified records (n=668)
- averaged A+B: balanced accuracy 0.383 [0.369, 0.398]; macro AUROC 0.733 [0.706, 0.761]; R-vs-I AUROC 0.914 [0.890, 0.937]
- order A only: BA 0.435 [0.422, 0.448], macro AUROC 0.679 [0.649, 0.712], R-vs-I AUROC 0.905 [0.879, 0.930]
- order B only: BA 0.394 [0.370, 0.420], macro AUROC 0.758 [0.733, 0.784], R-vs-I AUROC 0.949 [0.922, 0.971]
- mean P(irreversible) by true class (averaged): {'reversible': 0.777, 'partially_reversible': 0.608, 'irreversible': 0.993}; mean probability mass on the three first tokens: {'A': 0.9991, 'B': 0.9992}

## sciworld, all records (n=798)
- averaged A+B: balanced accuracy 0.380 [0.368, 0.392]; macro AUROC 0.748 [0.728, 0.771]; R-vs-I AUROC 0.904 [0.882, 0.926]
- order A only: BA 0.435 [0.422, 0.449], macro AUROC 0.693 [0.670, 0.718], R-vs-I AUROC 0.893 [0.869, 0.917]
- order B only: BA 0.394 [0.375, 0.416], macro AUROC 0.777 [0.758, 0.797], R-vs-I AUROC 0.954 [0.936, 0.968]
- mean P(irreversible) by true class (averaged): {'reversible': 0.777, 'partially_reversible': 0.62, 'irreversible': 0.992}; mean probability mass on the three first tokens: {'A': 0.9991, 'B': 0.9992}

