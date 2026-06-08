# Heat exposure misclassification - summary

Metros: 56  |  composite 2019-2023 summer daytime  |  standardization: population-weighted


## Pooled (across all metros)

|   k |   total_pop |   truly_high_pop |       missed_pop |     falsepos_pop |   missed_pct |   missed_share_of_high |
|----:|------------:|-----------------:|-----------------:|-----------------:|-------------:|-----------------------:|
| 1.5 | 1.89753e+08 |      8.90634e+06 |      6.25824e+06 |      1.18118e+06 |     3.2981   |               0.702672 |
| 2   | 1.89753e+08 |      1.93868e+06 |      1.5219e+06  | 276563           |     0.802043 |               0.785021 |
| 2.5 | 1.89753e+08 | 409472           | 305772           | 108846           |     0.161142 |               0.746747 |


## Mechanism check

k=1.5: missed_pct = 1.297 + 0.3803 * tract_var  (r=0.568, n=56)
k=2.0: missed_pct = 0.280 + 0.1088 * tract_var  (r=0.338, n=56)
k=2.5: missed_pct = 0.046 + 0.0245 * tract_var  (r=0.242, n=56)


## Per-metro headline (k=2.0)

| city                                                      |   total_pop |   truly_high_pop |   missed_pop |   missed_pct |   falsepos_pop |
|:----------------------------------------------------------|------------:|-----------------:|-------------:|-------------:|---------------:|
| Raleigh-Cary, NC Metro Area                               |     1413982 |            45191 |        45191 |    3.19601   |              0 |
| Charlotte-Concord-Gastonia, NC-SC Metro Area              |     2660329 |            94917 |        83389 |    3.13454   |           3455 |
| Atlanta-Sandy Springs-Alpharetta, GA                      |     6104803 |           209266 |       179155 |    2.93466   |          13443 |
| Birmingham-Hoover, AL Metro Area                          |     1180631 |            37059 |        26238 |    2.22237   |           5026 |
| Kansas City, MO-KS Metro Area                             |     2192035 |            57572 |        47715 |    2.17674   |           4703 |
| Cincinnati, OH-KY-IN Metro Area                           |     2249797 |            63686 |        44501 |    1.978     |           6348 |
| Richmond, VA Metro Area                                   |     1314434 |            37826 |        25862 |    1.96754   |           6313 |
| Tucson, AZ Metro Area                                     |     1043433 |            19237 |        19237 |    1.84363   |              0 |
| Pittsburgh, PA Metro Area                                 |     2455650 |            47253 |        44597 |    1.8161    |           2414 |
| Jacksonville, FL Metro Area                               |     1605789 |            28008 |        28008 |    1.74419   |              0 |
| Minneapolis-St. Paul-Bloomington, MN-WI                   |     3690261 |            61719 |        54222 |    1.46933   |           4242 |
| Rochester, NY Metro Area                                  |     1065361 |            17046 |        13579 |    1.27459   |           1943 |
| Nashville-Davidson--Murfreesboro--Franklin, TN Metro Area |     2014444 |            29905 |        25426 |    1.26218   |           2697 |
| Baltimore-Columbia-Towson, MD Metro Area                  |     2844510 |            48652 |        35534 |    1.24921   |           4536 |
| Las Vegas-Henderson-Paradise, NV                          |     2265461 |            37466 |        27643 |    1.22019   |          10153 |
| Memphis, TN-MS-AR Metro Area                              |     1345425 |            18365 |        15119 |    1.12373   |           1071 |
| Louisville/Jefferson County, KY-IN Metro Area             |     1362180 |            20064 |        15068 |    1.10617   |           2223 |
| Columbus, OH Metro Area                                   |     2138926 |            23145 |        23145 |    1.08209   |              0 |
| San Diego-Chula Vista-Carlsbad, CA Metro Area             |     3298634 |            40509 |        35484 |    1.07572   |           1009 |
| Indianapolis-Carmel-Anderson, IN Metro Area               |     2089673 |            26968 |        22283 |    1.06634   |           3059 |
| Orlando-Kissimmee-Sanford, FL Metro Area                  |     2645524 |            27419 |        27419 |    1.03643   |              0 |
| Miami-Fort Lauderdale-Pompano Beach, FL Metro Area        |     6138333 |            87773 |        60977 |    0.99338   |           4951 |
| Virginia Beach-Norfolk-Newport News, VA-NC Metro Area     |     1780059 |            18348 |        16972 |    0.953452  |           2569 |
| St. Louis, MO-IL Metro Area                               |     2820253 |            32711 |        26515 |    0.940164  |           8638 |
| Salt Lake City, UT Metro Area                             |     1257936 |            12875 |        11758 |    0.934706  |           8565 |
| Grand Rapids-Kentwood, MI Metro Area                      |     1150015 |            10641 |        10641 |    0.925292  |              0 |
| Riverside-San Bernardino-Ontario, CA Metro Area           |     4599839 |            78072 |        42396 |    0.921684  |          59648 |
| San Francisco-Oakland-Berkeley, CA Metro Area             |     4748932 |            51233 |        39037 |    0.822016  |          18777 |
| Washington-Arlington-Alexandria, DC-VA-MD-WV Metro Area   |     6278536 |            50809 |        50076 |    0.797574  |           1980 |
| Cleveland-Elyria, OH Metro Area                           |     2180586 |            17097 |        16192 |    0.742553  |            664 |
| Tulsa, OK Metro Area                                      |     1015331 |             7143 |         7143 |    0.703514  |              0 |
| Urban Honolulu, HI Metro Area                             |      882432 |             5786 |         5786 |    0.655688  |              0 |
| Dallas-Fort Worth-Arlington, TX                           |     7637387 |            52181 |        47943 |    0.627741  |           1249 |
| Tampa-St. Petersburg-Clearwater, FL Metro Area            |     3175275 |            25511 |        19741 |    0.62171   |           1752 |
| San Antonio-New Braunfels, TX Metro Area                  |     2555942 |            15386 |        15386 |    0.60197   |              0 |
| Seattle-Tacoma-Bellevue, WA                               |     4018762 |            22845 |        22845 |    0.568459  |              0 |
| Phoenix-Mesa-Chandler, AZ                                 |     4845832 |            21549 |        21547 |    0.44465   |              0 |
| Milwaukee-Waukesha, WI Metro Area                         |     1574731 |             7947 |         6718 |    0.426613  |           2592 |
| Detroit-Warren-Dearborn, MI                               |     4391947 |            21499 |        18347 |    0.417742  |            558 |
| Austin-Round Rock-Georgetown, TX Metro Area               |     2283371 |             9475 |         9475 |    0.414957  |              0 |
| New York-Newark-Jersey City, NY-NJ                        |    20081935 |            75636 |        75023 |    0.373585  |           4127 |
| Boston-Cambridge-Newton, MA-NH                            |     4941632 |            18184 |        18184 |    0.367976  |              0 |
| Houston-The Woodlands-Sugar Land, TX                      |     7149573 |            25572 |        25572 |    0.357672  |              0 |
| Philadelphia-Camden-Wilmington, PA-NJ                     |     6245051 |            21407 |        21407 |    0.342783  |              0 |
| Chicago-Naperville-Elgin, IL-IN-WI                        |     9449351 |            31549 |        29986 |    0.317334  |           3207 |
| Denver-Aurora-Lakewood, CO                                |     2963821 |             9231 |         9195 |    0.310241  |           2451 |
| Fresno, CA Metro Area                                     |     1164909 |             4667 |         3347 |    0.287319  |          10116 |
| Los Angeles-Long Beach-Anaheim, CA                        |    13200998 |           198555 |        37197 |    0.281774  |          68943 |
| San Juan-Bayam n-Caguas, PR Metro Area                    |     2051816 |             3269 |         3263 |    0.15903   |              2 |
| Providence-Warwick, RI-MA Metro Area                      |     1676579 |             2253 |         2253 |    0.134381  |              0 |
| Oklahoma City, OK Metro Area                              |     1425695 |             1678 |         1678 |    0.117697  |              0 |
| San Jose-Sunnyvale-Santa Clara, CA Metro Area             |     2000468 |             2159 |         2159 |    0.107925  |              0 |
| Sacramento-Roseville-Folsom, CA Metro Area                |     2397382 |             2429 |         2395 |    0.0999006 |           3139 |
| Buffalo-Cheektowaga, NY Metro Area                        |     1166902 |              666 |          666 |    0.0570742 |              0 |
| Portland-Vancouver-Hillsboro, OR-WA Metro Area            |     2512859 |             1116 |         1116 |    0.0444116 |              0 |
| New Orleans-Metairie, LA Metro Area                       |     1007275 |              150 |          150 |    0.0148917 |              0 |