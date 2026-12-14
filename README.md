# Multidisciplinary Design Optimization for Additive Manufacturing

## Project Overview

This project presents a Multidisciplinary Design Optimization (MDO) framework for identifying suitable additive manufacturing resources in customized product development using Artificial Neural Networks (ANN) and the Non-dominated Sorting Genetic Algorithm II (NSGA-II).

The framework integrates multiple engineering disciplines to simultaneously optimize product functionality, customer-specific performance requirements and manufacturing costs.

A customized 3D-printed drone arm is considered a case study to demonstrate the computational implementation of the proposed framework.

## Objectives

- Identify suitable additive manufacturing materials and processes.
- Integrate multiple engineering disciplines into a unified optimization framework.
- Maximize product functionality utility.
- Maximize customer-specific personal performance utility.
- Minimize total manufacturing costs.
- Predict structural deformation using an ANN-based metamodel.
- Generate and analyze Pareto-optimal manufacturing alternatives.

## Multidisciplinary Framework

The project integrates three major engineering disciplines:

| Discipline | Purpose |
|---|---|
| Customer Preference Modeling | Evaluates functionality and customer-specific requirements |
| Additive Manufacturing Production Costing | Estimates material, fabrication, customization and setup costs |
| Structural Mechanics | Evaluates component mass and structural deformation |

## Technologies Used

- Python
- NumPy
- Matplotlib
- Scikit-learn
- Artificial Neural Networks (ANN)
- NSGA-II
- Multi-Objective Optimization
- Pareto Front Analysis

## Design Variables

The optimization framework considers three major design variables:

| Variable | Description | Type |
|---|---|---|
| Mr | Material selection | Discrete |
| Pr | Manufacturing process selection | Discrete |
| L | Component length | Continuous |

## Materials and Manufacturing Processes

| Material | Manufacturing Process |
|---|---|
| ABS | FDM |
| PA12 | SLS |
| CF-Nylon | FDM / SLS |
| AlSi10Mg | SLM |

**Manufacturing technologies:**

- Fused Deposition Modeling (FDM)
- Selective Laser Sintering (SLS)
- Selective Laser Melting (SLM)

## Mathematical Formulation

The multi-objective optimization problem considers:

- Maximize functionality utility (UF).
- Maximize personal performance utility (UP).
- Minimize total manufacturing cost (TC).

The objective vector is expressed as:

`Minimize F(X) = [-UF(X), -UP(X), TC(X)]`

The optimization is performed subject to:

- Maximum allowable structural deformation of 6 mm.
- Manufacturing process dimensional limitations.
- Material–process compatibility.
- Component length ranging from 100 to 300 mm, subject to process-specific limits.

Structural deformation is modeled using the cantilever beam equation:

`δ = FL³ / 3EI`

## Artificial Neural Network (ANN)

An ANN-based structural metamodel is developed to predict component deformation using synthetic data generated from analytical structural equations.

| Parameter | Configuration |
|---|---|
| Model | MLPRegressor |
| Input variables | Length, Young's modulus, applied force |
| Input neurons | 3 |
| Hidden layers | 2 |
| Neurons per hidden layer | 32 |
| Output | Structural deformation |
| Total synthetic samples | 4000 |
| Training samples | 3200 |
| Testing samples | 800 |
| Evaluation metric | R² Score |

## NSGA-II Optimization

NSGA-II is implemented to explore the manufacturing design space and identify non-dominated solutions.

| Parameter | Configuration |
|---|---|
| Population size | 100 |
| Maximum generations | 200 |
| Design variables | 3 |
| Objective functions | 3 |
| Crossover probability | 0.9 |
| Mutation probability | 0.2 |
| Mutation strength | 0.1 |
| Random seed | 42 |

The algorithm incorporates:

- Population initialization
- Objective function evaluation
- Constraint handling
- Non-dominated sorting
- Crowding distance calculation
- Tournament selection
- Crossover and mutation
- Elitist population selection
- Pareto front generation

## Project Workflow

```mermaid
flowchart TD
    A[Customer and Engineering Requirements] --> B[Design Variables]
    B --> C[Material and Process Selection]
    C --> D[Multidisciplinary Analysis]
    D --> E[Customer Preference Modeling]
    D --> F[ANN Structural Metamodel]
    D --> G[AM Production Costing]
    E --> H[Objective Function Evaluation]
    F --> H
    G --> H
    H --> I[Constraint Evaluation]
    I --> J[NSGA-II Optimization]
    J --> K[Pareto Optimal Solutions]
    K --> L[Manufacturing Resource Selection]
```

## Results and Visualization

The optimization framework generates multidimensional Pareto-optimal solutions representing trade-offs between functionality, personal performance and manufacturing costs.

The visualization includes:

- Combined three-dimensional Pareto front.
- Individual ABS–FDM Pareto front.
- Individual CF-Nylon–FDM Pareto front.
- Individual CF-Nylon–SLS Pareto front.
- Individual AlSi10Mg–SLM Pareto front.
- Cost versus functionality utility.
- Cost versus personal performance utility.

These visualizations support engineering decision-making by identifying economical and high-performance manufacturing alternatives.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/MDO-Additive-Manufacturing.git
cd MDO-Additive-Manufacturing
```

### 2. Install the required dependencies

```bash
pip install numpy matplotlib scikit-learn
```

### 3. Run the project

```bash
python MDO_NSGA_II_Updated.py
```

## Applications

- Customized product development
- Additive manufacturing resource selection
- Robotics component optimization
- Lightweight structural design
- Intelligent manufacturing systems
- Engineering design automation
- Industrial decision-support systems

## Limitations

- Structural analysis is based on simplified cantilever beam equations.
- ANN training uses synthetic analytical data.
- Manufacturing costs and material properties are assumed parameters.
- Physical manufacturing and experimental validation have not been performed.
- The current implementation considers a limited number of materials and manufacturing processes.

## Future Scope

- Integration of Finite Element Analysis (FEA).
- Experimental validation using manufactured components.
- Integration of real-time manufacturing cost data.
- Extension to additional materials and manufacturing processes.
- Development of an interactive optimization dashboard.
- Integration with Model-Based Systems Engineering (MBSE).
- Extension to complex multidisciplinary engineering systems.

## Reference Research Paper

Yao, X., Moon, S. K., & Bi, G. (2017).

*Multidisciplinary design optimization to identify additive manufacturing resources in customized product development.*

Journal of Computational Design and Engineering, Volume 4, Issue 2, Pages 131–142.

The present project is a Python-based adaptation of the reference methodology using a customized drone arm as an alternative engineering case study.

## Author

**H A Uday Bhasker**

M.Tech – Systems Engineering

Department of Mechanical Engineering

Mahindra University, Hyderabad, India

**Research Interests:** Artificial Intelligence, Robotics, Systems Engineering, Multidisciplinary Design Optimization and Intelligent Manufacturing.

## Acknowledgements

This project was developed as part of the Multidisciplinary Design Optimization coursework at Mahindra University under the guidance of Assistant Professor Aishwarya Deshpande.