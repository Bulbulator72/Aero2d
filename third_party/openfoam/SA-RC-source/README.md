This folder contains the implementation of the Spalart Allmaras model with the addition of a correction for the system rotation and the curvature presented in Alletto 2024 (https://journal.openfoam.com/index.php/ofj/article/view/97)

In oder to compile the code run ./Allwmake and to remove all files generated with the compilation run ./Allwclean.

The ./testCases folder contains the verification and validation cases presented in the paper Alletto 2024 (https://journal.openfoam.com/index.php/ofj/article/view/97)

In order to run the test cases execute the ./Allrun script contained in the corresponding folder. All figures presenting the comparison of the current implementation with reference works are generated at the end of the execution of the Allrun scripts.

