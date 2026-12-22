# GPU destinations (2026-12-14)

| Case | CPU ms | GPU to host ms | GPU resident ms | MeshLib ms | Manifold ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| slice Small | 0.0031 | 0.3941 | 0.32055 | — | — |
| slice Medium | 0.0178 | 0.7165 | 0.62845 | — | — |
| slice Huge | 0.0746 | 2.1518 | 1.97665 | — | — |
| slice Giant | 0.1491 | 4.91065 | 4.57275 | — | — |
| collision Small | 0.6361 | 0.4632 | 0.4035 | — | — |
| collision Medium | 11.3009 | 0.71765 | 0.64945 | — | — |
| collision Huge | 6.79395 | 0.9029 | 0.82855 | — | — |
| collision Giant | 24.1734 | 1.45125 | 1.3533 | — | — |
| repair Small | 0.1929 | 0.4881 | 0.2948 | — | — |
| repair Medium | 6.8681 | 0.74885 | 0.3121 | — | — |
| repair Huge | 125.8397 | 7.3897 | 0.7616 | — | — |
| repair Giant | 819.8378 | 37.70115 | 4.69815 | — | — |
| offset Small | 0.48125 | 0.4222 | 0.343 | — | — |
| offset Medium | 3.67815 | 2.39375 | 1.70065 | — | — |
| offset Huge | 34.0145 | 35.0749 | 22.9701 | — | — |
| offset Giant | 162.71515 | 148.9091 | 94.41725 | — | — |
| outliers Small | 0.15935 | 0.4402 | 0.371 | — | — |
| outliers Medium | 2.2915 | 0.55425 | 0.437 | — | — |
| outliers Huge | 51.0289 | 2.7875 | 1.4377 | — | — |
| outliers Giant | 252.6893 | 12.69525 | 6.32775 | — | — |
| adjacency Small | 0.0594 | 0.18565 | 0.1073 | — | — |
| components Small | 0.0037 | 0.1526 | 0.08985 | — | — |
| neighbourhoods Small | 0.1966 | 0.3613 | 0.29195 | — | — |
| levelset Small | 0.18945 | 0.44305 | 0.2611 | — | — |
| levelset Medium | 0.46265 | 0.8754 | 0.31245 | — | — |
| levelset Huge | 1.39945 | 1.9074 | 0.4376 | — | — |
| segmentation Small | 0.0185 | 0.19295 | 0.1066 | — | — |
| facenormals Small | 0.0028 | 0.1976 | 0.099 | — | — |
| facenormals Medium | 0.0265 | 0.3115 | 0.0964 | — | — |
| facenormals Huge | 0.32185 | 2.98445 | 0.20775 | — | — |
| facenormals Giant | 1.9771 | 14.30865 | 0.43445 | — | — |
| vertexnormals Small | 0.0072 | 0.2136 | 0.11645 | — | — |
| vertexnormals Medium | 0.099 | 0.39865 | 0.22995 | — | — |
| vertexnormals Huge | 0.64795 | 1.7603 | 0.3695 | — | — |
| vertexnormals Giant | 3.2567 | 7.65465 | 0.9898 | — | — |
| vertexnormalsuniform Small | 0.0091 | 0.2336 | 0.13785 | — | — |
| vertexnormalsuniform Medium | 0.10785 | 0.4335 | 0.25675 | — | — |
| vertexnormalsuniform Huge | 0.72055 | 1.8577 | 0.4534 | — | — |
| vertexnormalsuniform Giant | 3.08185 | 7.71945 | 1.17325 | — | — |
| meshops Small | 0.0031 | 0.2083 | 0.1192 | — | — |
| meshops Medium | 0.0912 | 0.9381 | 0.13015 | — | — |
| meshops Huge | 1.10145 | 14.47665 | 0.37815 | — | — |
| meshops Giant | 8.7489 | 82.68225 | 0.6314 | — | — |
| meshopscopy Small | 0.0017 | 0.1646 | 0.0912 | — | — |
| meshopscopy Medium | 0.0458 | 0.5414 | 0.0964 | — | — |
| meshopscopy Huge | 0.5152 | 7.673 | 0.2709 | — | — |
| meshopscopy Giant | 4.2647 | 44.3206 | 0.4057 | — | — |
| meshopssubset Small | 0.0016 | 0.2212 | 0.1512 | — | — |
| meshopssubset Medium | 0.0461 | 0.4317 | 0.1665 | — | — |
| meshopssubset Huge | 0.5047 | 4.32745 | 0.48675 | — | — |
| meshopssubset Giant | 3.67005 | 21.09525 | 1.5701 | — | — |
| split Small | 0.0792 | 0.49795 | 0.30095 | — | — |
| split Medium | 2.12275 | 1.05865 | 0.53845 | — | — |
| split Huge | 35.81055 | 10.07865 | 3.1009 | — | — |
| split Giant | 183.71035 | 47.05875 | 12.96315 | — | — |
| boolean Small | 1.5867 | 1.79685 | 1.4792 | — | — |
| boolean Medium | 2.28675 | 2.4776 | 1.85615 | — | — |
| boolean Huge | 5.2267 | 9.74175 | 4.0933 | — | — |
| boolean Giant | 12.79715 | 36.2872 | 9.2773 | — | — |
| minkowski Small | 0.8473 | 5.83925 | 5.36755 | — | — |
| obb Small | 0.29105 | 0.3147 | 0.24885 | — | — |
| obb Medium | 33.21885 | 0.4654 | 0.39275 | — | — |
| obb Huge | — | 1.476 | 1.40955 | — | — |
| obb Giant | — | 10.32255 | 10.23665 | — | — |
| cleanup Small | 0.0101 | 0.1349 | 0.1349 | — | — |
| cleanup Medium | 0.409 | 0.141 | 0.141 | — | — |
| cleanup Huge | 4.5616 | 0.2575 | 0.2574 | — | — |
| cleanup Giant | 21.1207 | 1.08265 | 1.0825 | — | — |
| geodesic Small | 0.0158 | 0.3484 | 0.2818 | — | — |
| geodesic Medium | 1.0496 | 0.65965 | 0.5005 | — | — |
| geodesic Huge | 41.782 | 5.95115 | 3.24965 | — | — |
| geodesic Giant | 280.51405 | 24.35765 | 11.08805 | — | — |
| icp Small | 6.7585 | 2.19495 | 2.13115 | — | — |
| icp Medium | 29.1364 | 5.10405 | 5.03145 | — | — |
| icp Huge | 33.69625 | 4.8409 | 4.76925 | — | — |
| icp Giant | 44.68705 | 5.95265 | 5.8851 | — | — |
| refit Small | 0.3867 | 0.23315 | 0.1471 | — | — |
| refit Medium | 5.6362 | 0.42955 | 0.3383 | — | — |
| refit Huge | 21.41665 | 1.86045 | 1.7546 | — | — |
| refit Giant | 92.48865 | 8.69355 | 8.478 | — | — |
| measure Small | 0.0031 | 0.0818 | 0.08175 | — | — |
| measure Medium | 0.01735 | 0.0808 | 0.08075 | — | — |
| measure Huge | 0.05155 | 0.0873 | 0.08725 | — | — |
| measure Giant | 0.2368 | 0.13615 | 0.1361 | — | — |
| fidelity Small | 0.16535 | 0.0873 | 0.0873 | — | — |
| fidelity Medium | 6.6738 | 0.3617 | 0.3616 | — | — |
| fidelity Huge | 312.5771 | 7.37485 | 7.37465 | — | — |
| fidelity Giant | 3328.30045 | 76.1927 | 76.19215 | — | — |

## Hull (2026-11-19)

| Case | CPU ms | GPU to host ms | GPU resident ms | MeshLib ms | Manifold ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| hull Small | 0.11355 | 1.314225 | 1.261275 | 0.1459 | 0.1978 |
| hull Medium | 2.509925 | 13.813225 | 13.33255 | 2.27235 | 4.02265 |

## Hull (2026-11-29)

| Case | CPU ms | GPU to host ms | GPU resident ms | MeshLib ms | Manifold ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| hull Huge | — | 5472.5764 | 5467.4041 | 22.7568 | — |
| hull Giant | — | 44191.8481 | 44040.1401 | 125.5899 | — |

## Minkowski (2026-11-30)

| Case | CPU ms | GPU to host ms | GPU resident ms | MeshLib ms | Manifold ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| minkowski Medium | 21.13505 | 13622.01255 | 13612.19295 | — | 6.1954 |
