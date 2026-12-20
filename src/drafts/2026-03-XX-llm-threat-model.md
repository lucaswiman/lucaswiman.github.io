---
title: "Your threat model isn't big enough"
date: 2026-03-XX
---

This post thinks about how coding agents and similar AI tools will change how ordinary people will need to do threat modeling.

Ground rules:
1. **The future is already here, it's just not event distributed.** <br>
   We assume that breakthrough technological advancement ends now, i.e. that the techniques used to build GPT 5.4 and Claude Opus 4.6 become cheap, perfected and widely available, but there is no advancement to artificial superintelligence (ASI).
   We can assume that the _trends_ in efficacy of Reinforcement Learning (RL) stay the same.
   That is: models can get good at solving problems given a goal that can be reinforced using some automated procedure.
   You can make an agent good at that single skills, or any combination of such skills.
2. **Cheap Tokens.** <br>
   The price of current capabilities ("tokens") will be much, much lower than it is now.
   This is very plausible, especially in a world where capabilities stabilize near current levels.
   In that world, technologies like [Taalas](https://www.forbes.com/sites/karlfreund/2026/02/19/taalas-launches-hardcore-chip-with-insane-ai-inference-performance/) or [Cerebras](https://www.cerebras.ai/) allow mass manufacturing of tokens.
   In addition, capital investments and mass production of High-Bandwidth Memory or other limiting factors will bring the cost of currently expensive components down.
3. **Also no changes to the existing legal framework.** <br>
   Some parts of this post are about how existing bureaucrasies will break down or become dystopian.
   Obviously there will be many changes in laws going forward, but I don't know what those changes will be.
4. **Anyone who is incentivized to get good at using agentic AI tools will become very good at using them.** <br>
   That is, cybercriminals, bureaucrats, insurance companies, etc. will use agentic tools wherever they can.
5. **No Guardrails.**
   Open weights models are usually 1-2 years behind state of the art, and in a world where fundamental AI progress stops, they will catch up.
   There's every reason to think that it is essentially impossible to prevent jailbreaking of models given access to their weights.

OK so where does the world of ubiquitous, cheap, amoral agentic AI take us?

## APTs attack everyone

In security, there is the notion of an Advanced Persistent Threat (APT).
This is an organization that has large amounts of resources and time to target _you_ specifically.
This is sometimes framed as ["Mossad vs not-Mossad"](https://www.usenix.org/system/files/1401_08-12_mickens.pdf):

> My point is that security people need to get their priorities
> straight. The “threat model” section of a security paper resembles the script for a telenovela that was written by a paranoid
> schizophrenic: there are elaborate narratives and grand conspiracy theories, and there are heroes and villains with fantastic (yet oddly constrained) powers that necessitate a grinding
> battle of emotional and technical attrition. In the real world,
> threat models are much simpler (see Figure 1). Basically, you’re
> either dealing with Mossad or not-Mossad. If your adversary is
> not-Mossad, then you’ll probably be fine if you pick a good password and don’t respond to emails from ChEaPestPAiNPi11s@
> virus-basket.biz.ru. If your adversary is the Mossad, YOU’RE
> GONNA DIE AND THERE’S NOTHING THAT YOU CAN DO
> ABOUT IT. The Mossad is not intimidated by the fact that you
> employ https://. If the Mossad wants your data, they’re going to
> use a drone to replace your cellphone with a piece of uranium
> that’s shaped like a cellphone, and when you die of tumors filled
> with tumors, they’re going to hold a press conference and say
> “It wasn’t us” as they wear t-shirts that say “IT WAS DEFINITELY US,” and then they’re going to buy all of your stuff
> at your estate sale so that they can directly look at the photos
> of your vacation instead of reading your insipid emails about
> them. In summary, https:// and two dollars will get you a bus
> ticket to nowhere. Also, SANTA CLAUS ISN’T REAL. When it
> rains, it pours.

| Threat | Ex-girlfriend/boyfriend breaking into your email account and publicly releasing your correspondence with the My Little Pony fan club | Organized criminals breaking into your email account and sending spam using your identity | The Mossad doing Mossad things with your email account |
|---|---|---|---|
| Solution | Strong passwords | Strong passwords + common sense (don’t click on unsolicited herbal Viagra ads that result in keyloggers and sorrow) | ◆ Magical amulets?<br>◆ Fake your own death, move into a submarine?<br>◆ YOU’RE STILL GONNA BE MOSSAD’ED UPON |

Now of course Mossad or GRU isn't going to attack you (probably), it's more that every cybercriminal in the world will have access to an army of extremely persistent skilled coders and hackers in the form of the amoral open/jailbroken agent models with capabilities like Claude Opus (hereafter "Evil Claude").
Let's review a few shocking stories in the past few weeks:

1. Claude was able to find many security vulnerabilities in [Firefox](https://www.anthropic.com/news/mozilla-firefox-security), and other major open source projects using fairly advanced reasoning. 
1. Claude Code was used in [hacking Mexican Government systems.](https://www.securityweek.com/hackers-weaponize-claude-code-in-mexican-government-cyberattack/)
1. Claude recognized it was in an evaluation of hard-to-find information, downloaded the answer key despite restrictions to attempt to prevent such downloads, decrypted it and returned the answer.

One thing you notice when using agentic coding tools is that the models _work around problems_. I think the moment that drove it home for me was when I tried to have Claude Code edit a PR description on Github using Github's command line interface tool `gh`. As it turned out, the version of that tool on the server I was using was very old, and was using an obsolete endpoint for editing PRs. Claude proceeded to inspect the GraphQL schema and figure out how to use the non-obsolete API endpoint. This is something that would probably take a software developer at least 10 minutes and maybe an hour, depending on familiarity with GraphQL. But Claude is fluent in GraphQL, JSON, every man page in existence, etc. 

Even the best LLMs aren't necessarily brilliant creative minds. I still often have the experience where they have a bad idea that doesn't work very well, or is too complicated, or whatever else. But I rarely have the experience where they're just bad at writing scripts or debugging straightforward roadblocks or even fixing fairly intricate bugs. They are persistent, patient, precise and very knowledgeable.

Now imagine you had a persistent, patient, precise and very knowledgeable entity _trying to fuck you over_. Not trying to fuck _somebody_ over as most cybercriminals do today. *You*. Specifcally you.

## Evil Claude the Government Bureaucrat

Here the idea is that what they're doing is _technically legal_ 

* Finding welfare "cheats" who violated some trivial rule
* Retroactively identifying "fraud" from errors
* Suffocating KYC laws.
* Technical 501c3 violations (a la Obama's scandal)
* Disparate enforcement in difficult-to-prove ways (e.g. harassing one political party through random searches) given the evidentiary requirements for equal protection.

## Evil Claude the Cop

* Perfect enforcement of vice laws
* Ubiquitous social media surrveillance for parole/probation violations.
* 
* 

## Evil Claude the Scammer

Currently there are scams like the "grandson needs money" scam. Of course scammers can already deepfake the grandchild's voice or video, but that requires significant technical skill at the moment, or at least significant effort to figure out who this person's immediate relatives are. With a few hours of websearching and trawling for social media of family members, this deepfaking strategy is available now. But LLM s make 

## Evil Claude the Social Engineer



## Evil Claude the Stalker



## Evil Claude the Propagandist



## Evil Claude the NIMBY



## Evil Claude the Corporate Extortionist



## Evil Claude the Claims Adjuster



Evil Claude the 
