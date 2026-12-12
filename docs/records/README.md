# Records

One record per study done on this branch, under the contract ([../CONTRACT.md](../CONTRACT.md)). Name a record `<member>-<what it is>.md` (`qilin-contract-main-method.md`), so that two branches never pick the same name, and list it in [RESULTS.md](../RESULTS.md) section 6 with its one-line conclusion.

A record says:

1. the question, and how the answer will be read, written before the runs;
2. what was run: the configs or recipes, the kinds of frames and augmentations, the seeds, the machine, and the collection of the data;
3. what came out: the measures of `stk_algo.eval.report` with their intervals, main score and 2 s rule, and anything offline;
4. the commands, as a block a teammate can run;
5. what limits it: seeds, one evaluation, what was not run or not checked.

A record is frozen once written. When a later study overturns it, add one line at its top that names the new record.

The 39 records of the exploration that led to this branch are on `qilin/algo-generalization`, under `docs/records/`, in the team's archive, which is not public. They are cited here by number, as "record 4.21".
