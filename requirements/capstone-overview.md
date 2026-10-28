Source: https://docs.google.com/document/d/1zqN9Sj1RylrIgy07088v3tW2DtdkMT07lhRBdzG2UXw/edit

Exported September 16, 2026 during the shared School setup. Original source document, not student work.

---

**Project overview**

The semester project provides an opportunity to apply what you have learned in class to a real problem, read recent research, and develop an idea beyond the homework assignments. This year, all projects will share a common theme: trust and evidence in AI.

AI systems can now produce plausible predictions, code, explanations, designs, and control actions. Producing an output is only part of the engineering task. Before anyone relies on that output, someone still has to decide what it is for, what could go wrong, what would count as acceptable performance, how much evidence is enough, and when the system should not be used. These questions depend heavily on the domain. The right metric, the important failure cases, and the evidence needed before deployment may be very different in electrical engineering, mechanical engineering, control, medicine, finance, software, or another field.

Projects should therefore begin with a domain problem and an intended use, not with a model. You may start by asking whether machine learning can help with a task, but the project should move beyond that question. What would justify relying on the output? How different might the training and deployment conditions be? Can the system recognize when its answer is poorly supported? What should happen after a sensor, dataset, model, software component, document version, or operating environment changes? It is acceptable, and sometimes important, to conclude that the available evidence supports only a narrow result or does not support the proposed use at all.

The class includes students from many disciplines and departments. You are not expected to arrive as an expert in every aspect of your chosen domain, but you are expected to take the domain seriously. Each team should use appropriate sources \- for example, technical literature, standards, operating procedures, textbooks, existing tools, public records, or consultation with a knowledgeable person \- to identify what matters in that setting. A central goal of the project is for you to bring your own technical interests and subject-matter knowledge into the course, while learning how to support domain claims with evidence.

Large language models and AI agents are encouraged, but their use should be carefully designed. Using an AI agent to build a machine learning model is not by itself a sufficient project. The focus is on whether the resulting output can be relied on for a stated purpose, not merely whether an agent can assemble a pipeline from limited data. A careful project using linear regression, decision trees, clustering, or a small simulator may be stronger if it defines the domain requirements more clearly and evaluates the result more convincingly. A carefully designed combination of agentic AI and domain-specific tools can potentially get the best of both worlds.

The individual projects will also contribute to a class research survey, with the working title "From AI Output to Justified Use: Trust and Evidence Across Domains." The survey will ask what must be known before an AI output can be used in a real domain, what kinds of evidence different fields rely on, and what should happen when that evidence is missing or no longer applies. It will be organized around a tentative proposition: an AI model is not trustworthy in the abstract; a particular use is justified only to the extent that domain requirements and available evidence support it under stated conditions. Each team will produce a self-contained project report and a shorter, standardized case contribution. The class survey will synthesize the projects rather than paste the final reports together. Short case descriptions and a common comparison matrix may appear in an appendix or companion document.

This shared output matters from the beginning. Every team will maintain a one-sentence project thesis in a common form. At the proposal stage, the sentence states a question and an evaluation plan. At the milestone, it states the strongest preliminary conclusion. In the final submission, it states the narrowest conclusion that the evidence supports.

Due to the time constraint, select a topic that is tractable, start early, and manage the scope. The project deliverables include (1) project proposal (10% of the total project score), (2) milestone report (20%), (3) milestone poster presentation (10%), (4) spotlight presentation (10%), and (5) final report and class-survey contribution (50%). Please refer to the course webpage for deadlines.

Team size: teams of 2-4 students are highly encouraged. More is expected from teams with more than four students, and instructor approval is required.

Some project ideas will be contributed by industry partners. Teams may either select a partner-proposed problem and work with a designated domain contact, or develop an independent project and seek limited feedback from a partner who has expressed interest in the topic. Industry involvement is optional; independent and industry-connected projects will be evaluated by the same academic standards.

**Project categories**

Each team should identify one primary project category in the proposal. A project may combine several types of work, but naming the primary category will help keep the scope clear and allow projects with similar goals to be evaluated together.

1\) Application to a domain or case study: apply machine learning to a narrow problem in a particular domain. The project should describe the intended user or decision, the current non-AI procedure or simple baseline, the domain-specific requirements, and the evidence needed before the output could be used. A project that only trains a model on a convenient dataset is not sufficient.

2\) Reproduce, evaluate, or diagnose: reproduce a result from one or more papers, evaluate an existing system, or investigate a failure mode. Useful questions include whether the result survives a realistic data split, a new site or time period, missing or noisy sensors, a subgroup analysis, a conflicting document source, or a targeted stress test. If a published result cannot be reproduced, document the attempt and analyze the possible reasons.

3\) Survey or white paper: review trust and evidence for a well-defined problem or domain. The report should state how sources were selected, compare the types of evidence used in the literature or current practice, and identify what remains unsupported. A strong survey should end with a concrete evaluation protocol, case study, set of requirements, or decision process rather than a general list of concerns.

4\) Theory, algorithm, or system design: propose a method, architecture, checker, or analysis that improves reliability or makes the supporting evidence clearer. Examples include uncertainty calibration, abstention, monitoring, stress testing, safety filters, formal checking, or a procedure for deciding when re-evaluation is needed. State the assumptions carefully and compare with a credible baseline.

Because this is a short class project, the first three categories are recommended for most teams. Advanced students may pursue the fourth category, but a technically ambitious proposal should include a realistic minimum result that can be completed even if the full research idea does not work.

**What we expect from every project**

The projects may use different algorithms and domains, but they should share a common standard of reasoning. Every team should address the following points in a form appropriate to its project:

•  A specific domain, intended use, and decision. Who would use the output, and what could change because of it?

•  A domain requirement grounded in appropriate sources. What would count as a useful or acceptable result in this field, and who normally decides?

•  One main question that can be answered with the available time and evidence. Avoid goals such as "build a trustworthy AI system" or "improve accuracy" without further definition.

•  A credible baseline. This may be a simple machine learning method, a domain rule, an existing paper, a standard tool, or the current no-AI process.

•  A clear account of the data or other evidence. Explain where it came from, how it will be divided for development and evaluation, and what it can and cannot support.

•  At least one realistic change or difficult condition. Examples include a new time period, site, machine, user group, sensor, operating mode, document version, software dependency, or type of disturbance.

•  An analysis of uncertainty, unsupported cases, or failure. Depending on the project, the appropriate response may be to flag the output, abstain, use a fallback, request human review, collect more evidence, or repeat part of the evaluation.

•  A conclusion no broader than the evidence. A negative result, narrow result, or documented limitation can be a strong outcome when it is supported carefully.

•  A brief account of responsibility after deployment. Who would monitor the system, recognize a relevant change, and decide whether re-evaluation is needed?

•  A view of what would still be needed beyond the class project. What expertise, infrastructure, procedure, or professional role would be required to move from a promising result to responsible use?

•  A contribution that can be compared with other projects in the class survey.

Evidence should match the conclusion. A random train/test split can support performance on similar data, but it does not by itself show that a model will work at a new site, in a later season, or with a different sensor. A simulation supports claims about the modeled conditions, not automatically about real hardware. A formal proof or checker validates the statement and assumptions that were encoded; it does not show that the assumptions capture every relevant feature of the real system. A user survey can measure confidence or preference, but it is not evidence that an answer is correct. These boundaries should be stated explicitly rather than left for the reader to infer.

Terms such as safe, robust, explainable, guaranteed, and certified should be used carefully. Define the requirement, the assumptions, and the test or reasoning that supports the term. 

**Writing the project thesis**

All teams should maintain one sentence that states the project in a form that can be examined and revised. It is not a slogan and should not promise a positive result. A useful sentence identifies the domain decision, the system or practice being studied, the evidence that will be used, and the boundary of the proposed conclusion.

**A general proposal-stage template is:**

For \[user or decision\] in \[domain\], we will examine whether \[AI system, method, or current practice\] can support \[specific use or conclusion\] by comparing it with \[baseline or current process\] using \[data, tests, documents, simulation, formal reasoning, or human evidence\], including \[realistic change, difficult condition, or unsupported case\].

**A general final-stage template is:**

For \[user or decision\] in \[domain\], our evidence supports \[bounded conclusion\] under \[conditions\], but does not support \[broader use or changed condition\]; \[additional evidence, monitoring, fallback, or re-evaluation\] is needed before the broader claim can be made.

**The following versions may be easier to use for different project categories:**

•  Application or case study: For \[decision\] in \[domain\], we evaluate whether \[method or system\] can support \[specific use\] under \[conditions\] using \[evidence\] and \[baseline\]; our contribution is to determine \[what level of use, performance, or reliance is justified\].

•  Reproduction, evaluation, or diagnosis: We test whether the claim that \[published or assumed claim\] continues to hold for \[domain and use\] when \[realistic change or harder evaluation\] is introduced; our contribution is to identify \[where the claim holds, fails, or becomes uncertain\].

•  Survey or white paper: Across \[literature, standards, or current practice\] on \[domain task\], we examine what evidence is used to justify \[specific claim\] and propose \[requirements, evaluation protocol, or decision process\] for deciding when that claim should be accepted, narrowed, or withheld.

•  Theory, algorithm, or system design: We develop \[method, checker, architecture, or analysis\] to address \[reliability or evidence problem\] in \[domain\] and evaluate whether it improves \[criterion\] relative to \[baseline\] under \[stated assumptions and conditions\].

**Examples:**

•  For maintenance triage of rotating machinery, we examine whether a vibration-based classifier can support ranking likely fault types across machines, using a rule-based baseline and cross-machine evaluation; the project will determine whether a claim supported by a random split survives a change of machine or sensor.

•  For answers drawn from a versioned engineering manual, we evaluate whether a retrieval-based language model can provide a supported draft answer when its cited passage entails the answer, and whether it abstains when sources conflict or the needed information is absent.

•  Across published uses of machine learning for material-property prediction, we examine which test regimes are used to justify generalization to new material families and propose a minimum reporting protocol for claims that extend beyond interpolating among known compositions.

•  For checking algebraic solutions, we evaluate a workflow in which an AI system proposes a derivation and a symbolic tool or proof assistant checks the formal result; the conclusion will distinguish formal correctness of the encoded statement from whether the statement matches the original problem.

**Sample project directions**

The following ideas are starting points rather than fixed assignments. You may substitute another domain while preserving the central question. A basic version can use familiar algorithms and a public dataset. An advanced version may introduce a new method, formal analysis, higher-fidelity simulator, or original evaluation set.

•  How much data is enough for a specific claim. Choose a supervised learning problem and define a practical performance requirement before examining the results. Use repeated subsampling or learning curves to study how performance and uncertainty change with the amount of data. Possible domains include fault classification, predictive maintenance, load forecasting, or material-property prediction. An advanced project could examine rare operating modes, subgroup coverage, or which new examples would be most valuable to collect.

•  Training and deployment data do not match. Replace a random split with a split that reflects the domain, such as training on earlier months and testing on later months, training on one machine and testing on another, or training on one site and testing on a second site. Compare the conclusions from the random and realistic splits. You may then study recalibration, limited fine-tuning, feature normalization, or another response to the shift. The main result should state whether the original claim survived and under what conditions.

•  Sensor quality, missing data, and drift. Study how a model behaves when measurements are missing, delayed, noisy, biased, or gradually drifting. Use a domain where sensor quality has a clear physical interpretation, such as vibration monitoring, power-system measurements, robotics, or thermal control. Compare at least one simple response, such as imputation, a robust model, an input-quality monitor, or a fallback rule. Distinguish errors the model can detect from errors that remain hidden.

•  Uncertainty and the option not to answer. Add calibrated confidence, prediction intervals, prediction sets, or a reject option to an existing model. Evaluate the tradeoff between how often the system produces an answer and how often accepted answers are wrong. A basic project can use logistic regression or a tree-based classifier. The important question is not whether the confidence score looks reasonable, but whether it helps identify cases that should be withheld or sent for review.

•  Technical question answering with source support. Build or evaluate a small question-answering system over a collection of technical documents. Score whether the answer is correct and whether the cited passage actually supports it. Include questions for which the documents do not contain enough information, and require the system to say so. An advanced project could study conflicting document versions, retrieval failures, or whether a source display helps a domain expert review the answer efficiently.

•  AI-generated code with executable evidence. Use unit tests, property-based tests, static analysis, or a reference implementation to evaluate generated code. Separate code that passes the available tests from code that is correct under the intended specification. A useful project can show how weak test suites create false confidence and then design better tests. An advanced version may use formal specifications or compare human-written and AI-generated tests.

•  Mathematical solutions with a trusted checker. Allow a model to propose an algebraic derivation, numerical answer, or proof, while a symbolic tool or Lean checks the formal result. Report proposal success separately from verification success. Discuss what the checker does not establish, such as whether the theorem statement reflects the original natural-language problem or whether a physical modeling assumption is appropriate. An advanced project could study proof repair or counterexample generation.

•  Stress testing and failure search. Define a set of valid perturbations or scenarios and compare random testing with a simple targeted search for difficult cases. Examples include changing weather and demand in a load forecast, varying disturbances in a controller simulation, or creating semantically valid changes to text or images. The goal is not to collect a few dramatic examples, but to determine what kinds of failures are found, how often they appear under ordinary testing, and whether the supported claim should be narrowed.

•  Failure analysis across operating modes or subgroups. Aggregate accuracy can hide important weaknesses. Define domain-relevant groups before examining the results, such as equipment type, fault type, operating region, weather regime, document source, or problem difficulty. Report performance and uncertainty for each group and identify where the evidence is too sparse to reach a conclusion. An advanced version may develop an automatic slice-discovery method, but it must account for the fact that testing many slices can produce misleading findings.

•  A learned controller with a rule, filter, or fallback. Use a small simulator such as an inverted pendulum, thermal system, battery controller, or path-planning problem. Compare a learned policy with a simple controller, and add a separate rule or filter that rejects actions under specified conditions. Evaluate both task performance and fallback use under model mismatch or disturbances. Entry-level teams may focus on empirical evidence; advanced teams may study a formal safety or recoverability condition.

•  When should a model be evaluated again. Create several changes to a model-based workflow, such as a new training dataset, sensor replacement, model update, software change, new site, or seasonal shift. Decide which changes require no action, recalibration, partial re-testing, or a full evaluation. Test the proposed rule on versioned experiments. An advanced project could develop a statistical trigger or dependency map that identifies which previous results remain relevant after a change.

•  Do explanations improve appropriate reliance. Study whether an explanation helps people distinguish correct from incorrect AI outputs or merely makes the system appear more convincing. A possible comparison is no explanation, a confidence score, and an evidence-based explanation. Measure whether participants accept correct answers and reject incorrect ones, not only whether they report higher trust. Any collection of human-subject data requires instructor approval and the applicable institutional procedures; a project may instead use an existing public study or archived responses.

•  Domain deployment white paper or industry case study. Select a narrow workflow in an engineering or organizational setting and determine what would be required before an AI output could influence a decision. Describe the current process, stakeholders, consequences of failure, available evidence, and changes that would trigger re-evaluation. The final product should include a concrete evaluation plan, sample cases, or a starter benchmark rather than general recommendations. This format is suitable when access to operational data is limited but domain procedures and requirements are available.

**Project proposal and proposal presentation**

The proposal is intended to help you start early, agree on a topic, and receive feedback before substantial implementation begins. The written proposal should include:

•  Title of the project, full names of team members, primary project category, domain family, and the cross-cutting question that best describes the work, such as data sufficiency, distribution shift, human reliance, verification, failure diagnosis, monitoring, or re-evaluation.

•  Industry connection, if applicable: Is the project partner-proposed or student-proposed with partner consultation? Identify the expected contact, what information may be shared, and a viable plan if external access is limited.

•  Project thesis: complete the proposal-stage sentence template in one sentence.

•  Motivation and domain: What problem are you focusing on? Who would use the result, and why does the problem matter? What is the current process or baseline? Which domain sources will you use to identify requirements, and what expertise will you need to seek outside the team?

•  Project question: What specific conclusion will the project try to support, reject, or narrow? How is this different from simply applying a model to a dataset?

•  Methodology: What algorithms, papers, theoretical tools, documents, simulations, system components, or domain procedures do you plan to use?

•  Evaluation and evidence: What data or cases will be used for development and for independent evaluation? What metrics fit the domain? What realistic shift, failure condition, or unsupported case will you examine? What result would cause you to revise or reject the initial thesis?

•  Timeline and responsibilities: Break the project into smaller tasks. What will be complete by the milestone? What is the minimum viable final result? What domain, modeling, evaluation, and writing responsibilities will each team member take?

The written proposal should be around 300 to 500 words. Do not promise that a method will be better or trustworthy before running the study. Explain what you will test and what evidence would change your conclusion.

**Proposal grading (10 points total)**

**Written proposal, 10 points:**

•  Domain problem, intended use, and grounding in appropriate sources: 2 points.

•  Specific, testable project question and thesis: 2 points.

•  Baseline, evidence, evaluation, and difficult condition: 4 points.

•  Tractable scope, timeline, and division of responsibility: 2 point.

The proposal is mainly intended to make sure that you begin early and have a thoughtful, tractable plan. We expect the same general topic to continue through the remaining deliverables. Substantial changes require instructor approval, while reasonable narrowing based on evidence and feedback is encouraged.

**Milestone report**

The milestone report is intended to track progress and prepare for the final report. Treat it as an early draft that discusses preliminary results, failed attempts, and observations worth further investigation. The report should focus on your work and findings rather than repeating course material.

By the milestone, an experimental team should normally have a working data pipeline and baseline, a documented evaluation split, and at least one preliminary result. A survey team should have a defined search and selection procedure, a substantial set of sources, and an initial comparison of the evidence used in those sources. A theory or system team should have a precise problem statement, a basic implementation or formal setup, and at least one positive or negative test case.

The milestone report should explain:

•  Any revisions to the domain question, intended use, or scope since the proposal.

•  The current version of the one-sentence thesis.

•  What has been implemented, read, reproduced, or analyzed.

•  The baseline and preliminary results, including uncertainty or variation where appropriate.

•  What the current evidence appears to support and what remains unresolved.

•  The distribution shift, stress condition, failure case, or lifecycle change that will be studied next.

•  A draft of the team's class-survey case summary and comparison-matrix entry.

•  The plan for completing the final report and the contributions of each team member.

The milestone report should be at most three pages, including figures and appendix, in the NeurIPS format. Extra pages are allowed only for references. Include a Contributions section listing the effort of each team member.

**Milestone report grading (20 points total)**

•  Meaningful technical, empirical, analytical, or literature progress: 6 points.

•  Quality of the baseline, evidence, and evaluation design: 6 points.

•  Careful interpretation of preliminary results, uncertainty, and limitations: 4 points.

•  Clear plan for the remaining work, reproducibility, and team contributions: 2 points.

•  Coherent writing and a usable draft contribution to the class survey: 2 points.

A preliminary negative result is acceptable if the attempt, evidence, and next steps are documented carefully.

**Milestone poster presentation and discussion**

The milestone presentation will take the form of a poster session. Each team will prepare one poster using a common structure so that students can compare projects across domains. The exact physical or digital format will be announced based on course logistics. The poster should include:

•  Project title, team, domain, and primary project category.

•  The current one-sentence thesis, placed near the top.

•  The intended use and current non-AI process or baseline.

•  The domain requirement and the sources used to justify it.

•  The data or other evidence and the evaluation design.

•  At least one clear figure, table, example, or comparison showing substantive progress.

•  The strongest conclusion currently supported.

•  A failure, shift, unsupported case, or unresolved assumption.

•  The next test and the project's likely contribution to the class survey.

The poster should be understandable to a student outside the domain. Technical detail is welcome, but it should serve the main question rather than dominate the presentation.

**Milestone discussion activity**

The session will use two rounds so that half of the teams present while the other half review, and then the roles switch. Each student should visit at least one project close to their own field and one project from a different field. Reviewers will respond to four questions:

•  What is the strongest statement that the current evidence supports?

•  Where, if anywhere, is the interpretation broader than the evidence?

•  What test, comparison, domain source, or failure case would most improve the project?

•  What connection does this project have to another case in the class?

At the end of the session, each team will revise its thesis sentence and add its project to a shared synthesis board organized by cross-cutting questions such as data sufficiency, distribution shift, human reliance, verification, monitoring, re-evaluation, and abstention. This board will be used to form the section groups for the class survey.

**Milestone poster grading (15 points total)**

•  Substantive progress and technical soundness: 4 points.

•  Quality of the evidence and evaluation shown: 4 points.

•  A conclusion that is precise and no broader than the current evidence: 3 points.

•  Clear poster design and accessibility across disciplines: 2 points.

•  Quality of discussion, peer feedback, and revision after the session: 2 points.

**The class-level research survey**

The shared class output is intended to be a coherent research survey, not a proceedings volume and not a stack of unrelated project summaries. Its working question is: What must be established before an AI output can be used in a particular domain, and how do those requirements differ across fields?

**A tentative structure is:**

•  Introduction: why model capability is only one part of a complete engineering process.

•  Domain decisions and requirements: what different fields need an AI output to accomplish, and who is responsible for deciding whether it is acceptable.

•  Forms of evidence: data, realistic test splits, simulation, experiments, software tests, formal checking, expert review, user studies, and combinations of these sources.

•  Change and failure: distribution shifts, sensor or component changes, new populations, document and software versions, model updates, and other reasons that an earlier result may no longer apply.

•  Domain case studies: grouped into a manageable number of families, such as physical and engineered systems; scientific and mathematical reasoning; software and information systems; and human-facing or organizational decisions.

•  Cross-domain findings and open problems: recurring evidence gaps, points of disagreement across fields, and the new technical and professional roles needed to complete the AI engineering process.

The exact outline will be revised after the milestone poster session. The class should not assume in advance that every domain uses the same standard of proof or that one form of evidence is always superior. The purpose of the survey is to make the differences visible while identifying useful common questions.

Each team will contribute a 250-350 word case summary and one entry in a common comparison matrix. The matrix will record:

•  Domain and intended decision.

•  AI role in the workflow.

•  Current process or baseline.

•  Domain requirement and its source.

•  Evidence used in the project.

•  Evaluation boundary or difficult condition.

•  Strongest supported conclusion.

•  Appropriate response when the conclusion is unsupported or conditions change.

•  Person or role responsible for review, monitoring, or re-evaluation.

•  Most important open question.

After the milestone, teams will be organized into section groups based on cross-cutting questions rather than only by department. Each team will read at least two other case summaries and write a short synthesis note identifying a common pattern, a meaningful difference, or a disagreement that the class report should preserve. Section editors, selected from or assigned within the groups, will turn these notes into a connected draft. The instructor and course staff will coordinate the outline and edit for consistency, but each team remains responsible for the accuracy of its domain description, evidence, and citations.

The class survey will first be treated as a course report. Any public release or external submission will require a separate review for factual accuracy, permissions, confidential or human-subject material, and authorship. Participation in a course deliverable does not by itself determine authorship on a later publication; authorship will follow actual contributions to the revised manuscript.

**Spotlight presentation**

Each team will deliver a short final presentation, with the exact length to be announced, that summarizes the context and main findings of the project. It should be simple, visual, and accessible to fellow students. Emphasize the domain decision, one or two important results, the evidence behind them, the most important limitation, and the connection to a broader pattern in the class survey. Avoid spending most of the presentation on background or model architecture.

All teams are required to attend the session and provide feedback to the presenting teams. Detailed instructions will be released roughly two weeks before the event.

**Spotlight grading (10 points total)**

•  Clear statement of the domain problem and final thesis: 2 points.

•  Effective presentation of the main evidence and result: 3 points.

•  Appropriate treatment of limitations and unsupported cases: 2 points.

•  Clear, visual, and accessible communication: 2 points.

•  Connection to the broader class theme or survey finding: 1 point.

The class may also select one or two popular presentations. The winner or winners will receive two extra points out of the total 100 project points.

**Final report and class-survey contribution**

The final report should give a detailed description of the project and its findings. The write-up should be at most five pages, including figures and appendix, in the NeurIPS format. Extra pages are allowed only for acknowledgements and references. The separate class-survey contribution does not count toward the five-page limit.

You may reuse material from the milestone report, but we expect additional results and a more mature analysis. Projects in different categories may use somewhat different section titles, but every report should make the following information easy to find:

•  The domain problem, intended use, and final one-sentence thesis.

•  Relevant prior work, domain sources, and the baseline or current procedure.

•  The data, evidence sources, assumptions, and methodology.

•  The evaluation design, including the development/evaluation separation and the chosen shift or difficult condition.

•  Results with appropriate measures of variation, uncertainty, sensitivity, or source coverage.

•  Failure cases, limitations, and cases for which the output should not be used or the conclusion should be withheld.

•  A final conclusion that states what is supported, under which conditions, and what evidence would be needed to make a stronger claim.

•  A brief discussion of who would be responsible for monitoring, review, or re-evaluation in a real use.

•  The expertise, infrastructure, or professional role that would still be needed before the result could be used responsibly.

•  A Contributions section that details the contributions of each team member.

The strongest conclusion is often narrower than the initial motivation. For example, a report may show that a method meets a chosen error requirement on held-out data from two machines but fails after a sensor change. That supports a limited conclusion and a clear need for re-evaluation; it does not support a general claim that the method is reliable everywhere.

**The class-survey contribution should include:**

•  The final one-sentence thesis.

•  A 250-350 word case summary using the template below.

•  One completed comparison-matrix entry.

•  One figure, table, or example that may be used in the class report or appendix, with a self-contained caption and source information.

•  Three to six references most important to the domain case.

•  A short synthesis note connecting the project to at least two other class projects.

**Final component grading (45 points total)**

**Team project report, 35 points:**

•  Domain framing, intended use, and grounded requirements: 6 points.

•  Technical, empirical, analytical, or survey contribution: 8 points.

•  Quality of the evidence, baseline, and evaluation: 9 points.

•  Interpretation of uncertainty, failure, and the boundary of the conclusion: 6 points.

•  Clarity, organization, and reproducibility: 4 points.

•  Accurate contributions statement and responsible use of data or human input: 2 points.

**Class-survey contribution, 10 points:**

•  Accurate and concise case summary with a defensible final thesis: 4 points.

•  Complete comparison-matrix entry and appropriate source support: 2 points.

•  Useful cross-project synthesis rather than a restatement of the team's own report: 2 points.

•  Careful revision and fact-checking during the class editing process: 2 points.

Reports will be considered mainly relative to other reports in the same category and with the scope of a short class project in mind. A modest method evaluated carefully can receive a stronger score than an ambitious method supported by weak experiments.

**Templates to copy**

**Proposal template**

**Project title:**

**Team members:**

**Primary project category:**

**Domain family:**

**Cross-cutting question:**

**Project thesis:**

For \[user or decision\] in \[domain\], we will examine whether \[AI system, method, or current practice\] can support \[specific use or conclusion\] by comparing it with \[baseline or current process\] using \[evidence\], including \[realistic change, difficult condition, or unsupported case\].

**Motivation and domain:**

Describe the problem, intended user or decision, current process, and why the problem matters. Identify the domain sources you will use to define requirements and any expertise you will need to seek outside the team.

**Project question:**

State the specific conclusion that the project will try to support, reject, or narrow.

**Methodology:**

Describe the algorithms, papers, tools, documents, simulations, system components, or domain procedures you will use.

**Evaluation and evidence:**

Describe the development and evaluation data or cases, the baseline, the metrics, the difficult condition, and the result that would cause you to revise the thesis.

**Timeline and responsibilities:**

State what will be complete by the milestone, the minimum viable final result, and each team member's responsibilities.

**Milestone poster template**

**Project title, team, category, and domain**

**Current thesis:**

For \[user or decision\] in \[domain\], the evidence so far \[supports / does not support / is insufficient to determine\] \[bounded preliminary conclusion\] under \[conditions\]. The next test is \[shift, failure case, additional evidence, or comparison\].

**Intended use and current process:**

**Domain requirement and sources:**

**Evidence and evaluation design:**

**Baseline:**

**Main preliminary result:**

**Failure, shift, or unresolved assumption:**

**What the evidence currently supports:**

**Next step:**

**Connection to the class survey:**

**Final class-survey case template**

**Case title:**

**Domain and intended decision:**

**Team:**

**Final thesis:**

For \[user or decision\] in \[domain\], our evidence supports \[bounded conclusion\] under \[conditions\], but does not support \[broader use or changed condition\]; \[additional evidence, monitoring, fallback, or re-evaluation\] is needed before the broader claim can be made.

**Case summary, 250-350 words:**

Begin with the domain decision and current process. Explain the requirement that matters and where it comes from. Describe what the project studied, the baseline, and the evidence used. State the main result and the most important shift, failure, or limitation. End with the appropriate response when the output is unsupported and the open question that remains.

**Comparison-matrix entry:**

**Domain and decision:**

**AI role:**

**Current process or baseline:**

**Domain requirement and source:**

**Evidence used:**

**Evaluation boundary or difficult condition:**

**Strongest supported conclusion:**

**Response when unsupported or after change:**

**Responsible reviewer or monitor:**

**Open question:**

**Cross-project synthesis note, 150-250 words:**

Compare this case with at least two other projects. Identify one recurring pattern and one meaningful difference. Explain whether the same kind of evidence carries the same weight across the cases, and why or why not.

**Peer discussion form**

**Project reviewed:**

**Reviewer:**

**Reviewer perspective: domain reader / evidence reader / cross-domain reader**

**Strongest supported statement:**

**Possible unsupported leap or missing assumption:**

**Most valuable next test, source, or comparison:**

**Connection to another project or class-survey section:**

**Industry-connected projects**

Some project ideas will be contributed by industry partners, especially power-system organizations connected through the Virginia Tech Power and Energy Center (PEC). These projects give students a chance to work with a real operational question and to learn how evidence requirements are set in practice. Industry involvement is optional; independent projects are evaluated by the same standards.

1\) Partner-proposed project. An organization provides a focused problem it is actively considering and identifies a domain contact. The partner may share an anonymized scenario, public or synthetic data, a simulator, technical documents, an evaluation procedure, or periodic feedback. The instructor supervises the project; the team remains responsible for the analysis, communication, and final conclusions.

2\) Student-proposed project with partner consultation. A team develops its own project and may contact a partner who has expressed interest in the topic. The partner may help the team understand current practice, validate assumptions, or interpret results, but is not expected to define or manage the project. Access to a partner is not guaranteed, and the team should have a plan that remains viable without external data or repeated meetings.

Before contacting a partner, the team should be able to explain the intended use, current baseline, main evidence gap, and one-semester question. Treat the partner's comments as domain input, not as a substitute for literature, data, or evaluation. Do not request or accept confidential, controlled, personal, or security-sensitive information without instructor approval. Any public release of a partner-connected case requires separate permission.

A list of partner-proposed problems and interested contacts will be posted as they become available. Students may also propose a suitable organization or expert, but should discuss the contact plan with the instructor first.

**Project ideas and resources**

The following readings provide useful starting points. Students are not expected to read all of them. Select the resources that match the project question and technical level.

•  NIST AI Risk Management Framework. A broad framework for connecting AI risks, intended uses, measurement, and management. [https://www.nist.gov/itl/ai-risk-management-framework](https://www.nist.gov/itl/ai-risk-management-framework)

•  Model Cards for Model Reporting. Mitchell et al. A practical way to document intended uses, evaluation conditions, and limitations of a trained model. [https://arxiv.org/abs/1810.03993](https://arxiv.org/abs/1810.03993)

•  Datasheets for Datasets. Gebru et al. Questions for documenting why a dataset was created, what it contains, how it was collected, and how it should or should not be used. [https://arxiv.org/abs/1803.09010](https://arxiv.org/abs/1803.09010)

•  WILDS. Koh et al. Datasets and evaluation settings built around realistic distribution shifts across domains and environments. [https://wilds.stanford.edu/](https://wilds.stanford.edu/)

•  Robust Gymnasium: A Unified Modular Benchmark for Robust Reinforcement Learning. Gu et al. A modular benchmark for testing reinforcement-learning methods under disruptions to observations, actions, rewards, and environments, with tasks in control, robotics, safe RL, and multi-agent RL. [https://arxiv.org/abs/2502.19652](https://arxiv.org/abs/2502.19652)

•  A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. Angelopoulos and Bates. An accessible technical introduction to prediction sets and intervals. [https://arxiv.org/abs/2107.07511](https://arxiv.org/abs/2107.07511)

•  Formalizing Trust in Artificial Intelligence. Jacovi et al. A useful distinction among the conditions, causes, and goals of human trust in AI. [https://dl.acm.org/doi/10.1145/3442188.3445923](https://dl.acm.org/doi/10.1145/3442188.3445923)

•  Guidelines for Human-AI Interaction. Amershi et al. Design guidance for communicating capabilities, handling errors, and supporting appropriate human interaction with AI. [https://www.microsoft.com/en-us/research/project/guidelines-for-human-ai-interaction/](https://www.microsoft.com/en-us/research/project/guidelines-for-human-ai-interaction/)

•  Hidden Technical Debt in Machine Learning Systems. Sculley et al. A systems perspective on why a trained model is only one component of a reliable machine-learning product. [https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems)

**Lean learning resources:**  
•  The official learning page points students to installation guidance, the Natural Number Game, and starting paths for both programming- and mathematics-oriented learners. https://lean-lang.org/learn/

•  Theorem Proving in Lean 4 and Mathematics in Lean. The first introduces statements, tactics, and machine-checked proofs; the second provides exercises in formalizing ordinary mathematics with Mathlib. https://lean-lang.org/theorem\_proving\_in\_lean4/ and https://leanprover-community.github.io/mathematics\_in\_lean/

•  Functional Programming in Lean. A programming-oriented tutorial on using Lean as an executable language and proving properties of programs; the later chapters connect correctness with implementation and performance. https://lean-lang.org/functional\_programming\_in\_lean/

•  Lean video introductions. Patrick Massot's Formal Mathematics for Mathematicians and Mathematics Students provides a practical introduction to formalization. Leonardo de Moura's CAV 2024 keynote explains how Lean connects formal mathematics with software verification. https://youtu.be/tp\_h3vzkObo and https://www.youtube.com/watch?v=iM\_0Rxqqn7Y

•  Lean in engineering practice. Galois's real-time robotics example implements a balancing controller in Lean. AWS's Cedar case study demonstrates verification-guided software development using a Lean model, proofs, and differential testing. Foundations of Machine-Checked Control Theory in Lean is an advanced control example that formalizes Lyapunov stability and the small-gain theorem. https://www.galois.com/articles/real-time-robotics-control-in-the-lean-language, https://aws.amazon.com/blogs/opensource/lean-into-verified-software-development/, and https://arxiv.org/abs/2607.19727

Additional datasets, paper suggestions, starter notebooks, domain references, and industry-contributed cases will be posted on the course webpage as they become available.