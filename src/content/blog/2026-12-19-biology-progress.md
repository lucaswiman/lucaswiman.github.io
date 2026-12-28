---
title: "How big an impact will AI have on biology and medicine?"
date: 2026-12-19
description: "Why AI will drive huge gains in biology over a decade, yet physical wetlabs, robotics, land use, and clinical trials keep near-term cures years away."
---

**TL;DR:** I think that major medical breakthroughs on the scale of "curing cancer" are at a minimum several years away from being generally available to patients. 

**Epistemic Note:** I am a software developer with a math degree who worked at a diagnostic lab (not on the lab software). I have only second-hand experience in biology, though I have a lot of experience with how quickly AI agents are progressing.

<hr>

This post was inspired by these tweets:

[@bayeslord](https://x.com/bayeslord/status/2134147328332251243):

> Almost every biologist I see on x dot com says the same thing, something like: "The bottleneck to curing disease is not coming up with new hypotheses, drug candidates, etc.... therefore AI will not be curing cancer or any such nonsense that idiot AI bros (who don't understand biology) think" I'm utterly baffled by this. Have been for a while. Do you really think the big optimizing superintelligent machine won't increasingly be capable of optimizing the other parts of the pipeline? Or inventing entirely new ways of achieving goals? How confident are you that we're at the limits of optimization on all the stages? How confident are you we haven't been doing much of this in a way that will be seen as medieval in a few years? This has happened over generations with humans again and again by the way, so why are the rules different for AI and robotics? Are you sure there's something magical about humans standing at the bench compared to millions of superintelligently guided robots in gigantic automated labs? Which one do you predict will look more magical in ten years, human biologists or AI biologists? Are you sure there aren't a few OOMs left in the tank? Are you sure the limits of simulation are what you think they are? Are you sure you know the true limits of how much better this whole system can get? Are you sure?

[@julianboolean_](https://x.com/julianboolean_/status/2134386079755280446):

> +1 the outside view is that you should assess biologists making excellent inside view points about the various difficulties with biology the same as you assess mathematicians making excellent inside view points about the difficulties of proving Riemann or Schanuel

I think biologists and medical researchers _should_ take the experience of computer programmers and mathematicians seriously, which yields something like the following prediction: **Anything that requires only thinking and stuff that can be done on a computer will be automated.**

However, in biology, that likely won't lead to an immediate set of breakthroughs that will have practical applications. Some, but not all, of the practical issues with speeding up biological research can be addressed by near-term AI capabilities.

There are a number of factors at play:

## Work Restructuring

Of course, much of bio cannot be done in a computer, but much of it can. E.g.:

* **Formulaic writing** like bureaucratic minutiae, regulatory/IRB/compliance documentation, graphic generation for papers, many sections of papers themselves, etc.
* **Informatics**. This includes bioinformatics, various kinds of data mining (in particular in EHR systems), managing and tracking clinical trial participants/logistics/etc.
* **New or improved data collection methods**. Large scale image analysis from existing datasets, faster/better cytometry. Prosaic stuff like recording videos of someone working at a bench and generating a record of what they did and what data was collected, linking up timestamps to pieces of lab hardware. Coding agents are good enough that you can have them do stuff like this _ad hoc_ in a few minutes; whatever you need.
* **More reliable baseline**. There are a number of projects to identify fraudulent and sloppy research that pollutes the scientific record ([example](https://blacklight.science/)). Science where these sorts of papers aren't allowed and are filtered out will progress more quickly over the long term, because there will be fewer pointless dead ends. My understanding is that aside from straightforward P-hacking or fraud, much of the problem with reproducibility is that not enough detail is included in methods sections to actually reproduce the work. Agents will also help there since they can analyze large amounts of unstructured data and see if anything was missed.
* **New kinds of assays and equipment**. Superintelligent AIs could potentially massively improve assay chemistry, imaging devices, etc.

As with all knowledge work, this will yield a quite large but not earth-shattering productivity boost, just from existing or easily extrapolated capabilities of LLMs.

## Special-purpose Robotics

With current technology, special-purpose robotics will get cheaper to implement. Precise mapping of a workcell will get faster, with modern agents able to design components to be 3D printed, write more advanced video analysis software to map workcells much more quickly and diagnose issues. They should also make control software and integrations with a [LIMS](https://en.wikipedia.org/wiki/Laboratory_information_management_system) (or custom modules to run in that LIMS) dramatically faster to implement. With modern LLM agents, a prompt like the following is likely to work with comparatively minimal iteration (or possibly work out of the box):

> Design a workcell to achieve X assay using the robots and hardware we have in the lab. Build a simulation system for that workcell and write control software integrating the devices currently in inventory. Build mocks for each device based on the manufacturer's spec, connecting them to the serial bus of a VM running locally. Search the web, support forums, Github etc. to find cases where the devices deviate from the manufacturer's spec. Then produce artifacts to 3D print and an inventory of the cables and controllers I need to buy to connect the devices together. Make a sequence of assembly instructions I should follow. Be sure to simulate the paths of the cables to make sure none of them are in the path of the robot arm. [etc.]

I used to work at a diagnostic lab, and those sorts of things would take a team of very smart people with a lot of experience weeks to months to do. That kind of automation will be opened to many more research groups than currently have access to it.

## General Purpose Robotics

More speculatively, we can look at general-purpose (e.g. dextrous humanoid) robotics. If models get much better at general purpose robotics, wetlab biology will get cheaper. A $50K humanoid robot chassis is much cheaper than a human lab worker, and, at the least, can work closer to 24 hours per day than 6-12. I think dramatic progress in general purpose robotics is likely to happen soon, in part because coding agents and simulation software will get better at building RL training environments for robotics tasks IRL. This would require a number of dramatic leaps in intelligence and capabilities in the next year to make a big difference. I think those are very plausible, but far from certain.

Still, affordable humanoid robots that can do object manipulation and visual tasks about as well as a human can would remove some of the biologists' objections to very fast progress.

## In Silico

I think the lesson from mathematics is that for many tasks, sufficient _quantity_ can yield increases in _quality_. Agents will become much, much better at software than they currently are. This includes simulation software.

It's plausible that given absolutely enormously, inconceivably large amounts of software, specialized models, etc., more parts of biology will be amenable to in silico work than is currently believed. There may also be breakthroughs in related fields like physics, quantum chemistry, quantum computing, etc. which allow simulations at a higher fidelity than we currently have. Groups like [Lanyon AI](https://lanyon.ai/) are building fast, formally verified physical simulation software, and it's plausible there will be a shockingly large number of algorithmic breakthroughs in physical simulation.

## Land Use

Total lab space would also be a bottleneck for a "fast takeoff" / "biology foom" scenario, and here things get harder. Many kinds of labs need special stuff from the building and/or logistics: better air filtration, fume hoods, biohazard disposal, firefighter training, etc. Building _anything_ in America is a shitshow. New highly automated AI/robotics wetlabs will probably lead to a bigger NIMBY backlash than data centers are currently experiencing. I don't think that's necessarily bearish for AI wetlabs in Singapore or China, but it certainly is for the US.

There's also a "last mile" aspect to pretty much everything in medicine. At the diagnostic lab I worked at, much of the actual assay part of the work was automated in a few comparatively small workcells. A lot of the remaining space was taken up with activities like accessioning (processing new samples and putting them in the LIMS), fulfillment (sending out sample collection kits), data entry, administrative billing tasks, etc.

## Regulation and Clinical Trials

Developing new medications requires a sequence of FDA compliance tasks conducting several sequential clinical trials. Recruitment for a new trial can take a long time. The trials themselves might involve giving a treatment over several months. In the case of preventative medicine like a new cardiovascular drug or a cancer-screening technology, the base-rate of the condition is low. That means you need a large number of participants over a long period of time. Trials with thousands or tens of thousands of people are performed for the most important drugs that lower blood pressure or statins whose goal is primary prevention of heart disease. There is no way to speed up this data collection.[^1]

You can verify that it helps a surrogate endpoint like a biomarker, but even if AI can discover new biomarkers which are _perfectly correlated_ to a disease, establishing that they correlate so well and are still robustly accurate to interventions could take decades. Famous and extremely well-studied biomarkers like ApoB (atherosclerosis risk) or PSA (prostate disease) are still debated decades after their discovery.[^2]

So something like a new blood pressure medication with an established mechanism and a better side effect profile might be approved relatively quickly, but we already have quite effective drugs in that category.

##  The future

One area we might see very rapid progress is in fitting together general-purpose biologics and getting all of them to work with high specificity. We currently have a number of fairly broad capabilities, and this toolbox will expand. Looking at some current general-purpose technologies, we have:

* **Long-lived peptide hormones**. This category includes GLP-1 drugs among others. They depend on knowing what existing hormone or signaling peptide you want to target, then applying a suite of techniques to make it more long-lived inside the body.
* **Monoclonal antibodies (mAb)**. These attach to a given molecular target (e.g. a particular protein or sugar) with high specificity and let you "turn down" or "turn off" that target.
* **Short interfering RNA (siRNA)**. This delivers small segments of RNA into cells that interfere with the expression of certain genes (e.g. preventing a protein from being produced). The PCSK9 inhibitor inclisiran are a breakthrough drug in this category that can significantly lower ApoB.
* **mRNA**. These are segments of RNA which cause cells to produce a given protein. This is intended to provoke an immune response for a vaccine (e.g. against the COVID-19 spike protein) or to treat cancer.

Broadly these techniques reflect a desire for fine-grained control of particular proteins or classes of cells. These techniques make medicine more like software development, which AIs have excelled at. They allow coming up with a thesis of how to treat a disease&mdash;something like "I want there to be [more/less] of [protein/gene] X in Y [organ/cell type]"&mdash;and actually building it. The more selective you can make this, the fewer side effects it will have and the more direct test of the thesis. In each class, you could imagine scenarios where AI and automation could supercharge them.

* AI could help with target selection for monoclonal antibodies using analysis of large scale proteomics data sets and highly accurate computational modeling, preventing off-target effects. [_Speculation:_ Could an AI design an antibody _from scratch_, going from a selected target site to a DNA sequence encoding the antibody?]
* Large scale lab automation could build catalogs of highly-specific lipid nanoparticles that only attach to particular cell types. This would aid the RNA technologies in targeting precise parts of the body. [_Speculation:_ Could this be combined with highly-selective antibodies on the surface of the nanoparticle?] One major issue here is that being selective for a particular cell type in the lab may not translate to actually reaching that cell type in the body.
* AI could help select target sequences for siRNA and mRNA, which is much closer to all-in-the-computer bioinformatics work than most areas of drug design. This would be most useful for personalized cancer immunotherapy, where e.g. cancer sequences from a traditional or liquid biopsy need to be selected and put into the mRNA. I assume that Moderna has some automation for this in their cancer vaccine research, and generating the particular mRNA sequences once selected is probably amenable to traditional automation methods (which coding agents could help with, but probably not radically change). It would also be useful for making longer-lasting vaccines that choose evolutionarily stable motifs in diseases to train the immune system on.

There are other more niche-but-highly-personalized techniques[^3], like CAR T-cell therapy (modifying T cells from the patient's own immune system to kill their cancer). Here an AI might be most useful for cytometry or other laboratory staples, but could potentially design a gene edit to construct the right kind of T cell from scratch and apply it to the cancer directly from a liquid biopsy[^4].

Or consider phage therapy (target particular strains of bacteria with high selectivity). An AI that could design and culture a highly-selective phage for a patient's specific infection could be very useful. In the limit, it could take in the bacteria's genome and output a phage genome that could destroy it. That sounds like science-fiction, but fits with how modular neural networks are becoming. Hooking together an agentic orchestrator with a DNA language model and a protein model... it's not totally inconceivable. [This would be a scary world from a bioweapons perspective, but showcases how even shocking-sounding technology like designing viruses is dual use.]

In sum, I do think there will be very large changes in biology over @bayeslord's 10 years, but probably much smaller ones over 1-2. 10 years is enough for major new research discoveries, leading to drugs and other techniques and completing clinical trials. It's very plausible that a lot of diseases will be effectively cured during that time. 

_AI disclosure: I discussed the contents of this essay with Astra 6.3 and Gemini Neon, who suggested copy and factual edits and some structural changes. Any mistakes are my own._

[^1]: Astra 6.3 pointed out that a large effect size means you can run smaller trials or stop them earlier. You can increase the size of the trial to collect very sparse data more quickly. And you can recruit people with more risk factors to increase the prior probability of an event. These are fair points. If superintelligent AIs are able to make drugs that are very efficacious on acute conditions, the trials will be easier (assuming you can recruit those patients).
[^2]: A drug that lowers ApoB (usually indirectly measured as LDL-C) directly _causally_ reduces the progression of atherosclerosis; similarly for blood pressure and cardiovascular disease. A drug which lowers PSA wouldn't do anything in particular since it is downstream of the underlying disease process.
[^3]: If there are "miracle treatments" in a near term foom/infinite intelligence scenario, they would probably be for diseases like antibiotic-resistant infections or untreatable cancers, where "right to try" rules make it easier to give to patients.
[^4]: A liquid biopsy sequences cell-free DNA in the blood plasma, looking for tumor DNA. It's much easier to collect than a traditional biopsy.