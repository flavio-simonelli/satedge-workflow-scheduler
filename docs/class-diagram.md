# Diagramma delle classi

Rappresenta lo stato attuale di `src/satedge_workflow_scheduler`. Sono mostrati solo attributi e metodi principali. Sono omessi le eccezioni e le funzioni di modulo (gran parte di `rules`, `io` e `application` è fatta di funzioni).

Legenda: `<|..` implementa (per i `Protocol` anche solo strutturalmente), `<|--` eredita, `*--` composizione, `-->` associazione, `..>` usa o crea.

## 0. Pacchetti e dipendenze principali

Non sono disegnate le dipendenze verso `common` e `domain`, usate quasi ovunque. Fa eccezione `io`, che non dipende da `domain`: conosce solo i documenti dei file.

```mermaid
flowchart TD
    interface["interface/cli"] --> application
    application --> io
    application --> solvers
    application --> rules
    solvers --> rules
    rules --> domain
    domain --> common
```

## 1. Dominio

```mermaid
classDiagram
    direction LR
    class ProblemInstance {
        +name
        +horizon
        +plan_release
        +release_of()
        +new_requests()
    }
    class Network {
        +satellites()
        +outgoing()
        +incoming()
    }
    class Plane {
        +id
        +com
    }
    class Satellite {
        +id
        +plmm_capacity
        +hpc_rate
        +hpc_memory_capacity
        +can_host()
        +hpc_io_time()
    }
    class GroundStation {
        +id
    }
    class Arc {
        +source
        +target
        +capacity
        +latency
        +traversal_time()
    }
    class AlwaysAvailable
    class WindowedAvailability
    class Request {
        +id
        +priority
        +origin
        +release
        +deadline
        +raw_size
    }
    class Task {
        +execution_time
        +output_size
        +memory
    }
    class Priority {
        <<enumeration>>
    }
    class Solution {
        +status
        +outcome()
        +accepted_ids()
    }
    class Schedule {
        +restricted_to()
    }
    class TaskExecution {
        +request_id
        +task_index
        +satellite
        +start
        +end
    }
    class Transfer {
        +request_id
        +data_index
        +source
        +target
        +start
        +end
    }
    class RequestOutcome {
        +accepted
        +delivery_time
        +rejection_reason
    }
    class ObjectiveValue {
        +primary
        +response
        +total()
    }
    class TimeWindow {
        +start
        +end
    }
    class WindowSet

    ProblemInstance *-- Network
    ProblemInstance *-- "*" Request
    ProblemInstance *-- "1" Schedule : committed
    Network *-- "*" Plane
    Network *-- "1" GroundStation
    Network *-- "*" Arc
    Plane *-- "*" Satellite
    Satellite *-- WindowSet : hpc_windows
    Arc --> AlwaysAvailable : availability
    Arc --> WindowedAvailability : availability
    WindowedAvailability *-- WindowSet
    WindowSet *-- "*" TimeWindow
    Request *-- "*" Task
    Request --> Priority
    Solution *-- Schedule
    Solution *-- "*" RequestOutcome
    Solution *-- "0..1" ObjectiveValue
    Schedule *-- "*" TaskExecution
    Schedule *-- "*" Transfer
```

## 2. Solver: vista generale

```mermaid
classDiagram
    class Solver {
        <<Protocol>>
        +solve()
    }
    class MilpSolver {
        +solve()
        +run()
    }
    class SequentialSolver {
        +solve()
        +run()
    }
    class MilpConfig {
        +level
        +deadline
        +reductions
        +lazy
        +plmm_formulation
        +polish
        +warm_start
    }
    class SequentialConfig {
        +deadline
        +ordering
        +placement
        +routing
        +max_backtracks
        +verify
    }
    class SolverRun
    class SolveStatistics
    class Solution

    Solver <|.. MilpSolver
    Solver <|.. SequentialSolver
    MilpSolver --> MilpConfig
    SequentialSolver --> SequentialConfig
    MilpSolver ..> SolverRun : crea
    SequentialSolver ..> SolverRun : crea
    SolverRun *-- Solution
    SolverRun *-- SolveStatistics
```

## 3. Euristica sequenziale

```mermaid
classDiagram
    class SequentialSolver
    class RequestOrdering {
        <<Protocol>>
        +order()
    }
    class PriorityEdfOrdering
    class RequestScheduler {
        <<Protocol>>
        +schedule()
    }
    class EftScheduler {
        +schedule()
    }
    class Router {
        <<Protocol>>
        +routes_from()
    }
    class SafeIntervalRouter {
        +routes_from()
    }
    class Reservations {
        +hpc_busy()
        +arc_busy()
        +plmm_has_room()
        +with_schedule()
    }
    class RequestPlan
    class PlanFailure
    class TaskCandidate
    class RouteQuery
    class Route
    class Hop
    class Stay

    RequestOrdering <|.. PriorityEdfOrdering
    RequestScheduler <|.. EftScheduler
    Router <|.. SafeIntervalRouter
    SequentialSolver ..> RequestOrdering
    SequentialSolver ..> RequestScheduler
    SequentialSolver ..> Reservations
    EftScheduler --> Router
    EftScheduler ..> TaskCandidate
    EftScheduler ..> RequestPlan : successo
    EftScheduler ..> PlanFailure : fallimento
    Router ..> RouteQuery : riceve
    Router ..> Route : restituisce
    Router ..> Reservations : legge
    Route *-- "*" Hop
    Route *-- "*" Stay
    TaskCandidate --> Route : input_route
```

## 4. MILP: orchestrazione e backend

```mermaid
classDiagram
    class MilpSolver
    class SolveStrategy {
        <<Protocol>>
        +solve()
    }
    class DirectSolve
    class LazySolve
    class LazyConstraint {
        <<Protocol>>
        +group()
        +violations()
    }
    class LazyPlmm
    class ModelData
    class Reductions
    class ModelBuilder {
        +build()
    }
    class BuiltModel
    class DecisionVariables
    class Families
    class ModelSink {
        <<Protocol>>
        +add_var()
        +add_rows()
    }
    class MilpBackend {
        <<Protocol>>
        +set_objective()
        +set_bounds()
        +set_start()
        +solve()
        +write()
    }
    class GurobiBackend
    class FakeRecordingBackend
    class SolveParams
    class SolveResult
    class LinExpr
    class Row

    SolveStrategy <|.. DirectSolve
    SolveStrategy <|.. LazySolve
    LazyConstraint <|.. LazyPlmm
    LazySolve o-- "*" LazyConstraint
    MilpSolver ..> SolveStrategy
    MilpSolver ..> ModelData
    MilpSolver --> MilpBackend : factory
    ModelSink <|-- MilpBackend
    MilpBackend <|.. GurobiBackend
    MilpBackend <|.. FakeRecordingBackend
    MilpBackend ..> SolveParams
    MilpBackend ..> SolveResult
    ModelBuilder --> ModelData
    ModelBuilder --> ModelSink
    ModelBuilder --> Reductions
    ModelBuilder ..> BuiltModel : crea
    BuiltModel *-- DecisionVariables
    BuiltModel *-- Reductions
    BuiltModel *-- Families
    ModelSink ..> Row
    Row ..> LinExpr
```

La strategia usa anche le funzioni di `decoding`, `encoding`, `polish`, `objective` e `formulation_factory`. Per il warm start usa l'euristica sequenziale.

## 5. MILP: blocchi di vincoli

Tra parentesi angolari è indicato il tipo di variabili che il blocco fornisce.

```mermaid
classDiagram
    direction LR
    class ConstraintBlock {
        <<abstract>>
        +name
        +equations
        +requires
        +provides
        +variables()
        +rows()
        +build()
    }
    class OnSubset {
        +chosen()
    }
    class BuildContext
    ConstraintBlock ..> BuildContext

    ConstraintBlock <|-- AssignmentBlock
    ConstraintBlock <|-- TaskTimingBlock
    ConstraintBlock <|-- TaskOverlapBlock : OverlapVariables
    ConstraintBlock <|-- ComputingWindowBlock
    ConstraintBlock <|-- PathBlock : RoutingVariables
    ConstraintBlock <|-- StoreAndForwardBlock : TransmissionStarts
    ConstraintBlock <|-- ArrivalBlock
    ConstraintBlock <|-- LinkWindowBlock
    ConstraintBlock <|-- LinkContentionBlock : LinkOrder
    ConstraintBlock <|-- DeliveryBlock : DeliveryTimes
    ConstraintBlock <|-- FixedRouteBlock : FixedRoute
    ConstraintBlock <|-- FixedDelayBlock : DeliveryTimes
    ConstraintBlock <|-- TardinessBlock : TardinessTimes
    ConstraintBlock <|-- PlmmOccupationBlock : PlmmOccupation
    ConstraintBlock <|-- PlmmEventsBlock : EventVariables
    ConstraintBlock <|-- PlmmFlowBlock : FlowVariables
    ConstraintBlock <|-- CommittedTasksBlock
    ConstraintBlock <|-- CommittedTransfersBlock
    ConstraintBlock <|-- ArrivalWithoutBigMBlock
    ConstraintBlock <|-- ContactCapacityBlock
    OnSubset <|-- PlmmOccupationBlock
    OnSubset <|-- PlmmEventsBlock
    OnSubset <|-- PlmmFlowBlock
```

## 6. Application e verifica

```mermaid
classDiagram
    class SolverOptions {
        +method
        +deadline
        +level
        +time_limit
        +mip_gap
        +threads
        +verbose
    }
    class Result {
        +deadline
        +solution()
        +statistics()
    }
    class Summary {
        +instance
        +method
        +status
        +accepted
        +objective
        +violations
        +rejected()
    }
    class Violation {
        +constraint
        +request_id
        +message
    }
    class ProblemInstance
    class SolverRun

    Result *-- ProblemInstance
    Result *-- SolverRun
    Result *-- "*" Violation : check()
    Summary ..> Result : summarize()
```

Le violazioni vengono da `check()` in `rules.feasibility`. Le richieste impegnate hanno nell'istanza solo la parte non ancora finita del calendario: il MILP non le modella, e le loro attività riducono le finestre libere dell'HPC e dei link (`free_hpc_windows`, `free_transmission_windows`) e occupano la PLMM a intervallo fisso. I motivi di rifiuto stanno in `RequestOutcome.rejection_reason`; quelli di inammissibilità dell'istanza in `InfeasibleError.reasons`.

I casi d'uso (`solve`, `compare`, `check_result`) sono funzioni in `application/usecases`. I modelli `*Doc` in `io/documents` derivano tutti da `Document` (Pydantic) e descrivono il formato dei file. Un problema è uno scenario che indica quattro file: costellazione, timeline, richieste ed epoca. `io/normalize` controlla che la timeline copra la costellazione e scrive per esteso le finestre periodiche. `application/mapping` li converte da e verso il dominio, le configurazioni dei solver e i risultati.
