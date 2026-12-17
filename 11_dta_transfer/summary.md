| dataset | arm | reduce | seed | best_epoch | mse | rmse | pearson | spearman | ci | params_total | path |
|---|---|---|---|---|---|---|---|---|---|---|---|
| davis | gin | none | 42 | 323 | 0.2616 | 0.5115 | 0.8212 | 0.6864 | 0.8804 | 1297505 | davis_gin_s42 |
| davis | gin | none | 43 | 399 | 0.2651 | 0.5149 | 0.8184 | 0.6817 | 0.8771 | 1297505 | davis_gin_s43 |
| davis | gin | none | 44 | 482 | 0.2594 | 0.5093 | 0.8241 | 0.6892 | 0.8819 | 1297505 | davis_gin_s44 |
| davis | pooled | enet | 42 | 285 | 0.2818 | 0.5308 | 0.8061 | 0.6805 | 0.8758 | 1287713 | davis_pooled_enet_s42 |
| davis | pooled | enet | 43 | 392 | 0.2683 | 0.5180 | 0.8182 | 0.6865 | 0.8800 | 1287713 | davis_pooled_enet_s43 |
| davis | pooled | enet | 44 | 651 | 0.2607 | 0.5106 | 0.8215 | 0.6889 | 0.8819 | 1287713 | davis_pooled_enet_s44 |
| davis | pooled | ridge | 42 | 363 | 0.2610 | 0.5108 | 0.8229 | 0.6906 | 0.8827 | 1330209 | davis_pooled_ridge_s42 |
| davis | pooled | ridge | 43 | 391 | 0.2665 | 0.5163 | 0.8186 | 0.6755 | 0.8738 | 1330209 | davis_pooled_ridge_s43 |
| davis | pooled | ridge | 44 | 279 | 0.2739 | 0.5233 | 0.8118 | 0.6725 | 0.8719 | 1330209 | davis_pooled_ridge_s44 |
| davis | pooled | tree | 42 | 388 | 0.2712 | 0.5208 | 0.8136 | 0.6761 | 0.8740 | 1287201 | davis_pooled_tree_s42 |
| davis | pooled | tree | 43 | 292 | 0.2734 | 0.5228 | 0.8130 | 0.6785 | 0.8749 | 1287201 | davis_pooled_tree_s43 |
| davis | pooled | tree | 44 | 237 | 0.2778 | 0.5271 | 0.8093 | 0.6765 | 0.8740 | 1287201 | davis_pooled_tree_s44 |
| kiba | gin | none | 42 | 945 | 0.1664 | 0.4079 | 0.8695 | 0.8576 | 0.8716 | 1297505 | kiba_gin_s42 |
| kiba | gin | none | 43 | 699 | 0.1776 | 0.4215 | 0.8598 | 0.8433 | 0.8570 | 1297505 | kiba_gin_s43 |
| kiba | gin | none | 44 | 647 | 0.1801 | 0.4244 | 0.8576 | 0.8362 | 0.8539 | 1297505 | kiba_gin_s44 |
| kiba | pooled | enet | 42 | 838 | 0.1574 | 0.3968 | 0.8766 | 0.8696 | 0.8808 | 1326753 | kiba_pooled_enet_s42 |
| kiba | pooled | enet | 43 | 842 | 0.1569 | 0.3961 | 0.8773 | 0.8699 | 0.8808 | 1326753 | kiba_pooled_enet_s43 |
| kiba | pooled | enet | 44 | 892 | 0.1576 | 0.3970 | 0.8765 | 0.8702 | 0.8820 | 1326753 | kiba_pooled_enet_s44 |
| kiba | pooled | ridge | 42 | 991 | 0.1508 | 0.3883 | 0.8821 | 0.8763 | 0.8852 | 1346593 | kiba_pooled_ridge_s42 |
| kiba | pooled | ridge | 43 | 976 | 0.1545 | 0.3931 | 0.8790 | 0.8724 | 0.8834 | 1346593 | kiba_pooled_ridge_s43 |
| kiba | pooled | ridge | 44 | 935 | 0.1552 | 0.3940 | 0.8790 | 0.8745 | 0.8845 | 1346593 | kiba_pooled_ridge_s44 |
| kiba | pooled | tree | 42 | 826 | 0.1599 | 0.3999 | 0.8746 | 0.8668 | 0.8789 | 1323041 | kiba_pooled_tree_s42 |
| kiba | pooled | tree | 43 | 779 | 0.1585 | 0.3981 | 0.8758 | 0.8669 | 0.8790 | 1323041 | kiba_pooled_tree_s43 |
| kiba | pooled | tree | 44 | 756 | 0.1589 | 0.3986 | 0.8753 | 0.8664 | 0.8778 | 1323041 | kiba_pooled_tree_s44 |

davis gin    reduce=none  n=3 | MSE 0.2620 ± 0.0029 | CI 0.8798 ± 0.0024 | Pearson 0.8213 ± 0.0028 | Spearman 0.6858 ± 0.0038
davis pooled reduce=enet  n=3 | MSE 0.2703 ± 0.0107 | CI 0.8792 ± 0.0031 | Pearson 0.8153 ± 0.0081 | Spearman 0.6853 ± 0.0043
davis pooled reduce=ridge n=3 | MSE 0.2671 ± 0.0065 | CI 0.8762 ± 0.0058 | Pearson 0.8178 ± 0.0056 | Spearman 0.6795 ± 0.0097
davis pooled reduce=tree  n=3 | MSE 0.2741 ± 0.0033 | CI 0.8743 ± 0.0005 | Pearson 0.8119 ± 0.0023 | Spearman 0.6770 ± 0.0013
kiba gin    reduce=none  n=3 | MSE 0.1747 ± 0.0073 | CI 0.8608 ± 0.0094 | Pearson 0.8623 ± 0.0063 | Spearman 0.8457 ± 0.0109
kiba pooled reduce=enet  n=3 | MSE 0.1573 ± 0.0004 | CI 0.8812 ± 0.0007 | Pearson 0.8768 ± 0.0005 | Spearman 0.8699 ± 0.0003
kiba pooled reduce=ridge n=3 | MSE 0.1535 ± 0.0024 | CI 0.8844 ± 0.0009 | Pearson 0.8800 ± 0.0018 | Spearman 0.8744 ± 0.0019
kiba pooled reduce=tree  n=3 | MSE 0.1591 ± 0.0007 | CI 0.8786 ± 0.0007 | Pearson 0.8752 ± 0.0006 | Spearman 0.8667 ± 0.0003

saved C:/软件/WorkBuddyProject/binding_transfer_pack/output/result_table.csv
