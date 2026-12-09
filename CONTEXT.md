# Pitch prediction

Predicting an MLB pitcher's next pitch type and zone from what is known before the pitch is thrown, using Statcast pitch-by-pitch data.

## Pitches and at-bats

**Pitch**:
One ball the pitcher chose and threw; the unit of prediction.
_Avoid_: row, event

**Automatic ball / automatic strike**:
A ball or strike awarded without a pitch being thrown (pitch-clock violation or intentional walk). Not a pitch, never a label.
_Avoid_: violation pitch

**At-bat**:
One batter's turn against the pitcher, from the first pitch to its end; includes walks and hit-by-pitches.
_Avoid_: plate appearance, PA

**Truncated at-bat**:
An at-bat that ends without a batter result, e.g. a caught-stealing makes the third out.

**Count**:
Balls and strikes before the pitch.

**Times through the order**:
How many times the pitcher has faced the batting order in this game (1, 2, 3, 4+).
_Avoid_: TTO in prose

## Labels

**Pitch type**:
The Statcast pitch code (FF, SI, SL, ST, CH, ...); the first target.

**Zone**:
One of the 13 Statcast location zones where the pitch crosses the plate (1-9 inside the strike zone, 11-14 outside); the second target.
_Avoid_: location, region

**Arsenal**:
The pitch types a pitcher throws at least 3% of the time in pre-test data.
_Avoid_: repertoire, pitch mix

**OTHER**:
The label for any pitch type outside the pitcher's arsenal.

**Usage rate**:
The share of a pitcher's pitches that are a given pitch type.

## Pitchers

**Starter**:
A pitcher averaging at least 60 pitches per appearance.

**Core pool**:
The 30 starters with long, varied histories who are the main experiment.
_Avoid_: selected pitchers, top 30

**Broad pool**:
Every pitcher with at least 1,000 pre-test pitches; a superset of the core pool.

**Arsenal-change pitcher**:
A core pitcher who added a pitch type or shifted a pitch's usage rate by at least 10 points in 2026 before the All-Star break versus 2025.

## Time

**Train / validation / test**:
2023-2025 regular seasons / 2026 regular season through Jul 12 / 2026 regular season from Jul 16.

**Pre-test data**:
Train plus validation; the only data any choice may look at.

**History feature**:
A feature computed only from games on dates before the pitch's game.
_Avoid_: prior, rolling stat

**Feature group**:
One of five sets of inputs: game situation, at-bat sequence, in-game, pitcher history, batter history; the units of the ablation.

**League rate**:
The all-pitcher, all-batter value of a rate over the same history, used to steady small samples.

## Evaluation

**Pitcher-by-count lookup**:
The baseline that predicts each pitcher's historical pitch type and zone frequencies in the current count.
_Avoid_: count baseline, naive baseline

**Evaluation subset**:
A slice of the test set defined before results are seen: two-strike counts, high leverage, third time through the order or later, arsenal-change pitchers, postseason.

**High leverage**:
Runners in scoring position and a score difference of two runs or fewer.

**Predictability score**:
A pitcher's test log loss; lower means more predictable.
