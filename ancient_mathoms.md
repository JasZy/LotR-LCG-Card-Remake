# Ancient Mathoms: reworked player cards

Source: the project's own OCTGN packs (Core Set, Shadows of Mirkwood), linked from
https://thewhitetower.wordpress.com/ancient-mathoms/ . The text below is copied from the card
images in those packs; the set.xml text in the packs is outdated for several cards.
Originals compared against RingsDB (data/all_cards.json).

Stats are written as Willpower/Attack/Defense/Hit points. [W] [A] [D] [T] = willpower,
attack, defense and threat icons; [Leadership] [Tactics] [Spirit] [Lore] = resource icons.
"Changes" lists only what differs from the printed card.

---------------------------------------------------------------------------------------------
## CORE SET
---------------------------------------------------------------------------------------------

### Leadership

**Théodred** (01002, hero, threat 8, 2/2/0/4, Rohan. Noble. Warrior.)
Changes: willpower 1 → 2, defense 1 → 0. Text unchanged.
> Response: After Théodred commits to a quest, choose a hero committed to that quest. Add 1 resource to that hero's resource pool.

**Guard of the Citadel** (01013, ally, cost 2, 1/1/0/2, Gondor. Warrior.)
Changes: new ability (the original had no text).
> Response: After Guard of the Citadel commits to a quest, choose a hero. Until the end of the phase, any damage that would be assigned to that hero is assigned to Guard of the Citadel instead.

**Son of Arnor** (01015, ally, cost 2, 0/2/0/2, Dúnedain.)
Changes: cost 3 → 2; can engage any enemy not engaged with you.
> Response: After Son of Arnor enters play, choose an enemy not engaged with you. Engage that enemy.

**Silverlode Archer** (01017, ally, cost 3, 1/2/0/1, Silvan. Warrior.)
Changes: trait Archer → Warrior; new ability.
> Ranged.
> Response: After Silverlode Archer enters play, choose an enemy. Until the end of the round, that enemy gets -2 [A].

**Longbeard Orc-Slayer** (01018, ally, cost 4, 0/2/1/3, Dwarf. Warrior.)
Changes: new cost-reduction response added.
> Response: When you play Longbeard Orc-Slayer from your hand, discard the top 2 cards of your deck to reduce its cost by 2.
> Response: After Longbeard Orc-Slayer enters play, deal 1 damage to each Orc enemy in play.

**Brok Ironfist** (01019, unique ally, cost 6, 2/2/1/4, Dwarf. Noble. Warrior.)
Changes: gains Noble trait; new first response; second response reworded.
> Response: After you play Brok Ironfist from your hand, discard cards from the top of your deck until a Dwarf ally is discarded. Then, put that ally into play.
> Response: After a Dwarf hero you control leaves play, play Brok Ironfist from your hand at no cost.

**Ever Vigilant** (01020, event, cost 1)
Changes: any character instead of an ally; gives Ranged and Sentinel.
> Action: Ready a character. Until the end of the phase, that character gets Ranged and Sentinel.

**Common Cause** (01021, event, cost 0)
Changes: the readied hero also gets +1/+1/+1.
> Action: Exhaust a hero you control to choose and ready a different hero. That hero gains +1 [W], +1 [A], and +1 [D] until the end of the phase.

**Steward of Gondor** (01026, unique attachment, cost 2, Title.)
Changes: needs a Noble hero, enters play exhausted, no longer grants the Gondor trait; card trait Gondor removed.
> Play only if you control a Noble hero.
> Attach to a hero. Enters play exhausted.
> Action: Exhaust Steward of Gondor to add 2 resources to attached hero's resource pool.

**Celebrían's Stone** (01027, unique attachment, cost 2, Item. Artifact.)
Changes: no longer Restricted.
> Attach to a hero. Attached hero gains +2 [W].
> If attached hero is Aragorn, he also gains a [Spirit] resource icon.

### Tactics

**Thalin** (01006, hero, threat 9, 1/2/2/4, Dwarf. Warrior.)
Changes: second ability added.
> While Thalin is committed to a quest, deal 1 damage to each enemy as it is revealed by the encounter deck.
> Thalin quests using his [A] instead of his [W].

**Horseback Archer** (01030, ally, cost 2, 0/2/1/2, Rohan. Warrior.)
Changes: cost 3 → 2; trait Archer → Warrior; new ability.
> Ranged.
> Action: Spend 1 [Tactics] resource to give control of Horseback Archer to another player. Then, deal 1 damage to an enemy engaged with that player. Any player may trigger this action. (Limit once per round.)

**Blade Mastery** (01032, event, cost 1)
Changes: +2/+2 instead of +1/+1, but Warrior heroes only.
> Action: Choose a Warrior hero. That hero gains +2 [A] and +2 [D] until the end of the phase.

**Rain of Arrows** (01033, event, cost 1)
Changes: adds 1 extra damage to one enemy.
> Action: Exhaust a ranged character you control to deal 1 damage to an enemy engaged with a player. Then, deal 1 damage to each enemy engaged with that player.

**Swift Strike** (01037, event, cost 2)
Changes: readies the defender if it kills.
> Response: After a character is declared as a defender, deal 2 damage to the attacking enemy. If an enemy is destroyed by this effect, ready the defending character.

**Stand Together** (01038, event, cost 0)
Changes: new text.
> Response: After a character you control is declared as a defender against an enemy with an engagement cost higher than your threat, declare another character you control as an additional defender against this attack without exhausting them. If the defending characters take no damage, draw a card.

**Citadel Plate** (01040, attachment, cost 4, Item. Armor.)
Changes: Limit 1 per hero; new response.
> Attach to a hero. Restricted. Limit 1 per hero.
> Attached hero gains +4 hit points.
> Response: When attached character would be assigned damage as the result of an undefended attack, exhaust Citadel Plate to reduce that damage by 1.

**Dwarven Axe** (01041, attachment, cost 2, Item. Weapon.)
Changes: flat +1 [A] for everyone, extra boost on attack.
> Attach to a hero. Restricted.
> Attached hero gains +1 [A].
> Response: After attached hero is declared as an attacker, exhaust Dwarven Axe to give attached hero +1 [A] for this attack. (+2 [A] instead if attached hero is a Dwarf.)

### Spirit

**Lórien Guide** (01044, ally, cost 3, 1/1/0/2, Silvan. Scout.)
Changes: new enters-play response added.
> Response: After Lórien Guide enters play, choose a player. Each of that player's heroes gains +1 [W] until the end of the round.
> Response: After Lórien Guide commits to a quest, place 1 progress token on the active location.

**Strength of Will** (01047, event, cost 0)
Changes: 2 → 3 progress, draws a card on explore.
> Response: After you travel to a location, exhaust a [Spirit] character to place 3 progress tokens on that location. If this progress explores the location, draw a card.

**Will of the West** (01049, event, cost 1)
Changes: goes to the victory display instead of being removed from the game.
> Action: Add Will of the West to the victory display to choose a player. Shuffle that player's discard pile back into his deck.

**A Light in the Dark** (01052, event, cost 1)
Changes: cost 2 → 1. Text unchanged.
> Action: Choose an enemy engaged with a player. Return that enemy to the staging area.

**The Favor of the Lady** (01055, attachment, cost 2, Condition.)
Changes: new response.
> Attach to a hero. Attached hero gains +1 [W].
> Response: After an encounter card with surge is revealed, add The Favor of the Lady to the victory display to discard the next encounter card revealed without resolving its effects.

**Power in the Earth** (01056, attachment, cost 1, Condition.)
Changes: -1 → -2 threat.
> Attach to a location.
> Attached location gets -2 [T].

**Unexpected Courage** (01057, attachment, cost 2, Condition.)
Changes: Limit 1 per hero added.
> Attach to a hero. Limit 1 per hero.
> Action: Exhaust Unexpected Courage to ready attached hero.

### Lore

**Glorfindel** (01011, hero, threat 12, 3/3/1/5, Noble. Noldor. Warrior. Healer.)
Changes: gains Healer trait; heal also gives +1/+1/+1; limit once per phase (was per round).
> Action: Pay 1 resource from Glorfindel's pool to heal 1 damage on any character. Until the end of the phase, that character gains +1 [W], +1 [A], and +1 [D]. (Limit once per phase.)

**Daughter of the Nimrodel** (01058, ally, cost 3, 2/0/0/1, Silvan. Healer.)
Changes: willpower 1 → 2; gains Healer trait; heals when questing instead of exhausting.
> Response: After Daughter of the Nimrodel commits to the quest, heal 2 points of damage from any character.

**Lore of Imladris** (01063, event, cost 2)
Changes: also readies the character.
> Action: Choose and ready a character. Then, heal all damage from that character.

**Lórien's Wealth** (01064, event, cost 2)
Changes: cost 3 → 2; "may draw"; bonus with a Noldor or Silvan hero.
> Action: Choose a player. That player may draw 3 cards. Then, if you control a Noldor or Silvan hero, each other player may draw a card.

**Gandalf's Search** (01067, event, cost X)
Changes: X is now the number of players helped; each looks at 5.
> Action: Choose X players. Each of these players may look at the top 5 cards of their deck, add 1 to their hand, and return the rest to the top of the deck in any order.

**Beorn's Hospitality** (01068, event, cost 5)
Changes: Combat Action; heals all characters; engaged enemies can't attack.
> Combat Action: Choose a player. Heal all damage from each character controlled by that player. Until the end of the phase, each enemy engaged with that player cannot attack that player.

**Dark Knowledge** (01071, attachment, cost 1, Condition.)
Changes: Action instead of Response; can put a blank shadow card back on the deck.
> Attach to a hero. Attached hero gets -1 [W].
> Action: Exhaust Dark Knowledge to look at 1 shadow card dealt to an enemy. If it has no shadow effect, you may raise your threat by 2 to return it to the top of the encounter deck.

**Self-Preservation** (01072, attachment, cost 3, Skill.)
Changes: +2 hit points, Limit 1 per character, "up to 2".
> Attach to a character. Limit 1 per character. Attached character gains +2 hit points.
> Action: Exhaust Self-Preservation to heal up to 2 points of damage from the attached character.

---------------------------------------------------------------------------------------------
## SHADOWS OF MIRKWOOD CYCLE
---------------------------------------------------------------------------------------------

### Leadership

**Dáin Ironfoot** (02116, hero, threat 11, 1/2/3/5, Dwarf. Noble.)
Changes: static "while ready" boost becomes an exhaust action.
> Action: Exhaust Dáin Ironfoot to give each Dwarf character +1 [W] and +1 [A] until the end of the phase. (Limit once per phase.)

**Dawn Take You All** (02118, event, cost 2)
Changes: flips all shadow cards faceup first.
> Play after shadow cards have been dealt, before any attacks have resolved.
> Combat Action: Flip every shadow card in play faceup. Each player may choose and discard 1 shadow card.

**Dúnedain Cache** (02097, attachment, cost 1, Item. Signal.)
Changes: cost 2 → 1; gains Signal trait. Text unchanged.
> Attach to a hero.
> Attached hero gains the Ranged keyword.
> Action: Pay 1 resource from attached hero's pool to attach Dúnedain Cache to another hero.

**Dúnedain Quest** (02051, attachment, cost 1, Signal.)
Changes: cost 2 → 1. Text unchanged.
> Attach to a hero.
> Attached hero gains +1 [W].
> Action: Pay 1 resource from attached hero's pool to attach Dúnedain Quest to another hero.

**Dúnedain Watcher** (02096, ally, cost 2, 1/1/1/2, Dúnedain. Scout.)
Changes: cost 3 → 2; gains Scout trait. Text unchanged.
> Response: Discard Dúnedain Watcher from play to cancel the shadow effects of a card just triggered.

**Keen-eyed Took** (02073, ally, cost 2, 1/1/0/2, Hobbit.)
Changes: attack 0 → 1; gains Ranged; looks at / discards the encounter deck instead of the players' decks.
> Ranged.
> Response: After Keen-eyed Took enters play, look at the top card of the encounter deck.
> Action: Return Keen-eyed Took to your hand to discard the top card of the encounter deck.

**Parting Gifts** (02052, event, cost 0)
Changes: draws a card if 2+ resources move.
> Action: Move any number of resource tokens from a [Leadership] hero's resource pool to any other hero's resource pool. If at least 2 resources were moved by this effect, draw a card.

**Prince Imrahil** (02050, hero, threat 11, 2/3/2/4, Gondor. Noble. Warrior.)
Changes: gains Warrior trait. Text unchanged.
> Response: After a character leaves play, ready Prince Imrahil. (Limit once per round.)

**Rear Guard** (02074, event, cost 1)
Changes: Action (not Quest Action); every unique character committed, not only heroes.
> Action: Discard a [Leadership] ally to give each unique character committed to the quest +1 [W] until the end of the phase.

### Lore

**Bilbo Baggins** (02001, hero, threat 6, 1/1/2/2, Hobbit.)
Changes: threat 9 → 6. Text unchanged.
> The first player draws 1 additional card in the resource phase.

**Haldir of Lórien** (02057, unique ally, cost 4, 2/2/2/3, Silvan. Ranger. Scout.)
Changes: gains Ranger and Scout traits, Secrecy 1, and a Secrecy boost for Silvan allies.
> Ranged. Sentinel. Secrecy 1.
> The first Silvan ally you play each round gains Secrecy 1.

**Infighting** (02058, event, cost 1)
Changes: damage from up to three enemies.
> Action: Move any amount of damage from up to three enemies to another enemy.

**Longbeard Map-Maker** (02032, ally, cost 3, 2/1/1/3, Dwarf.)
Changes: willpower 1 → 2; limit added.
> Action: Spend 1 [Lore] resource to give Longbeard Map-Maker +1 [W] until the end of the phase. (Limit 3 times per phase.)

**Mirkwood Runner** (02123, ally, cost 3, 1/2/0/2, Silvan. Scout.)
Changes: second sentence added.
> While Mirkwood Runner is attacking alone, the defending enemy does not count its [D]. If the defending enemy shares a trait with an enemy in the victory display, Mirkwood Runner gets +2 [A] for this attack.

**Rivendell Minstrel** (02008, ally, cost 3, 2/0/0/1, Noldor. Minstrel.)
Changes: gains Minstrel trait. Text unchanged.
> Response: After you play Rivendell Minstrel from your hand, search your deck for 1 Song card and add it to your hand. Shuffle your deck.

**Rumour from the Earth** (02124, event, cost 1)
Changes: cost 0 → 1; new text.
> Response: After you travel to a non-unique location, exhaust a Scout or Ranger character to look at the top X cards of the encounter deck, where X is that location's printed threat. You may discard 1 of those cards. Return the rest to the top of the deck, in the same order.

### Neutral

**Radagast** (02059, unique ally, cost 5, 3/2/2/4, Istari.)
Changes: stats 2/1/1/3 → 3/2/2/4; resources and healing for Creature allies only.
> Radagast collects a resource each resource phase. These resources can be used to pay for Creature allies from your hand.
> Action: Spend X resources from Radagast's resource pool to heal X damage on a Creature ally.

**Shadow of the Past** (02125, event, cost 2)
Changes: any card from the encounter discard pile, not just the top one.
> Action: Search the encounter discard pile for a card and return it to the top of the encounter deck.

### Spirit

**Éomund** (02030, unique ally, cost 3, 2/1/1/3, Rohan. Noble. Scout.)
Changes: hit points 2 → 3; gains Noble and Scout traits; new first response; leave-play response limited.
> Response: After a Rohan ally leaves play, ready a Rohan ally and give it +1 [A]. (Limit once per phase.)
> Response: After Éomund leaves play, ready all Rohan characters. (Limit once per game.)

**Escort from Edoras** (02055, ally, cost 2, 2/0/0/1, Rohan.)
Changes: bonus is now a Response, discarded at the end of the phase.
> Response: After Escort from Edoras commits to the quest, it gains +2 [W] until the end of the phase. At the end of the phase, discard Escort from Edoras.
(The card image has a typo: "commits the the quest".)

**Mustering the Rohirrim** (02007, event, cost 0)
Changes: cost 1 → 0; optional whole-deck search for 2 [Leadership] resources.
> Action: Search the top 10 cards of your deck for a Rohan ally and add it to your hand. Then, you may spend 2 [Leadership] resources to search your entire deck for a Rohan ally and add it to your hand. Shuffle your deck.

**Nor Am I a Stranger** (02031, attachment, cost 1, Title.)
Changes: draws a card when played.
> Attach to a character.
> Attached character gains the Rohan trait.
> Response: After you play Nor Am I a Stranger from your hand, draw a card.

**Ride to Ruin** (02078, event, cost 1)
Changes: any Rohan character; can hit an enemy instead of a location (staging area only).
> Action: Discard a Rohan character you control to choose an enemy or location in the staging area. Deal 3 damage to that enemy, or place 3 progress tokens on that location.

**The Riddermark's Finest** (02077, ally, cost 2, 1/1/0/2, Rohan. Creature.)
Changes: no longer needs to exhaust.
> Action: Discard The Riddermark's Finest to place 2 progress tokens on any location.

**We Do Not Sleep** (02101, event, cost 5)
Changes: cheaper per Rohan hero; Quest Action, lasts the round, +1 [A].
> Reduce the cost to play We Do Not Sleep by 1 for each Rohan hero you control.
> Quest Action: Until the end of the round, Rohan characters gain +1 [A] and do not exhaust to quest.

**Westfold Horse-Breaker** (02006, ally, cost 1, 1/0/1/1, Rohan.)
Changes: cost 2 → 1. Text unchanged.
> Action: Discard Westfold Horse-Breaker to choose and ready a hero.

### Tactics

**Beorning Beekeeper** (02028, ally, cost 3, 2/2/1/3, Beorning.)
Changes: cost 4 → 3, willpower 1 → 2; new text.
> Response: After Beorning Beekeeper participates in an attack that destroys an enemy, discard Beorning Beekeeper to deal X damage to an enemy in the staging area, where X is the destroyed enemy's threat.

**Born Aloft** (02029, attachment, cost 0, Condition.)
Changes: Born Aloft returns the ally to your hand, then discounts your next card.
> Attach to an ally.
> Action: Discard Born Aloft to return attached ally to your hand. Reduce the cost of the next ally or event played this phase by 1 (by 2 instead if the returned ally has a printed cost of 3 or more), to a minimum of 1.

**Brand son of Bain** (02072, hero, threat 10, 2/3/2/3, Dale. Warrior.)
Changes: gains Warrior trait. Text the same apart from wording.
> Ranged.
> Response: After Brand son of Bain attacks and defeats an enemy engaged with another player, choose and ready a character controlled by that player.

**Descendant of Thorondor** (02075, ally, cost 3, 1/2/1/2, Creature. Eagle.)
Changes: cost 4 → 3; damage to any enemy in play (was staging area only).
> Descendant of Thorondor cannot have restricted attachments.
> Response: After Descendant of Thorondor enters or leaves play, deal 2 damage to an enemy in play.

**Landroval** (02053, unique ally, cost 5, 1/3/1/4, Creature. Eagle.)
Changes: gains Ranged; triggers when a hero leaves play (was "is destroyed").
> Ranged. Sentinel. Landroval cannot have restricted attachments.
> Response: After a hero card leaves play, return Landroval to his owner's hand to put that hero back into play, with 1 damage token on it. (Limit once per game.)

**Meneldor's Flight** (02076, event, cost 0)
Changes: your own Eagle only, but draws a card.
> Action: Return an Eagle ally to your hand to draw a card.

**Song of Mocking** (02099, attachment, cost 1, Song.)
Changes: now a Response for any single damage event.
> Attach to a hero.
> Response: When a hero would take any amount of damage, exhaust Song of Mocking to place that damage on the attached hero instead.

**Support of the Eagles** (02120, attachment, cost 3, Boon. Eagle.)
Changes: gains Eagle trait (so it can be searched as an Eagle card). Text unchanged.
> Attach to a [Tactics] hero.
> Action: Exhaust Support of the Eagles to choose an Eagle ally. Until the end of the phase, attached hero adds that ally's [A] or [D] (choose 1) to its own.

**To the Eyrie** (02054, event, cost 2)
Changes: puts the ally back into play instead of into your hand.
> Response: After an ally is destroyed, exhaust 1 Eagle character to return the ally to play instead of placing it in the discard pile.

=============================================================================================
# PART 2: FORUM DRAFTS (never released as an OCTGN set)
=============================================================================================

Source: the project lead's (Onidsen) posts in the FFG forum thread "Ancient Mathoms",
Jan 2020 to Jan 2021 (https://ffg-forum-archive.entropicdreams.com/topic/297173-ancient-mathoms/).
Text is copied from the posted card images. Where a card went through several versions, the
latest one posted is given; open choices are listed as Version A / B. The blog only ever
published finished posts for the Core Set and Shadows of Mirkwood, so everything below is
the draft state at the time the forum closed. The forum images are small, so a few words may
be uncertain; anything odd on the card itself is noted.

---------------------------------------------------------------------------------------------
## LATE REVISIONS TO CORE SET CARDS (Jan to Feb 2020)
---------------------------------------------------------------------------------------------
These replace or add to Part 1.

**Guard of the Citadel** (01013, ally, cost 2, 1/1/0/2, Gondor. Warrior.)
Changes from Part 1: also does not exhaust to quest.
> Guard of the Citadel does not exhaust to quest.
> Response: After Guard of the Citadel commits to the quest, choose a hero. Until the end of the phase, damage that would be assigned to that hero is assigned to Guard of the Citadel instead.

**Brok Ironfist** (01019, unique ally, cost 6, 2/2/1/4, Dwarf. Noble. Warrior.)
Changes from Part 1: discards the top 5 cards and puts any ally from your discard pile into play (not only a Dwarf).
> Response: After you play Brok Ironfist from your hand, discard the top 5 cards of your deck. Then, put an ally from your discard pile into play at no cost.
> Response: After a Dwarf hero you control leaves play, play Brok Ironfist from your hand at no cost.

**Horn of Gondor** (01042, unique attachment, cost 1, Item. Artifact.)
Changes: triggers on discarded characters too; new attack/defense debuff. In a later post (Jan 10) the
lead agreed to drop the Restricted keyword as well; the card image below still shows it.
> Attach to a hero. Restricted.
> Response: After a character is discarded or destroyed, exhaust Horn of Gondor to add a resource to the attached hero's resource pool.
> Combat Action: Exhaust Horn of Gondor to choose an enemy engaged with you. That enemy gets -1 [A] and -1 [D] until the end of the phase.

**Blade of Gondolin** (01039, attachment, cost 1, Item. Weapon.)
Changes: +1 [A] against every enemy, not only Orcs.
> Attach to a hero. Restricted.
> Attached hero gains +1 [A].
> Response: After attached hero attacks and destroys an enemy, place 1 progress token on the current quest.

**Wandering Took** (01043, ally, cost 2, 1/1/1/2, Hobbit.)
Changes: new threat reduction when it enters play; the card image no longer shows "(Limit once per round.)".
> Response: After Wandering Took enters play, reduce your threat by 2.
> Action: Reduce your threat by 3 to give control of Wandering Took to another player. Then, raise that player's threat by 3.

---------------------------------------------------------------------------------------------
## KHAZAD-DÛM
---------------------------------------------------------------------------------------------

**Dwalin** (03001, spirit hero, threat 9, 1/2/2/4, Dwarf. Warrior.)
Changes: gains Warrior trait; works against every enemy, extra against Orcs.
> Response: After Dwalin participates in an attack that destroys an enemy, reduce your threat by 1 (by 2 instead if the attack destroys an Orc enemy). Limit once per phase.

**Ever Onward** (03005, leadership event, cost X)
Changes: cost 3 → X; protects every player.
> X is the number of players in the game.
> Response: After the players quest unsuccessfully, the players do not raise their threat.

**Veteran of Nanduhirion** (03006, tactics ally, cost 4, 0/3/2/3, Dwarf. Warrior.)
Changes: new readying action.
> Veteran of Nanduhirion enters play with 1 damage on it.
> Action: Deal 1 damage to Veteran of Nanduhirion to ready it.

**Ancestral Knowledge** (03012, lore event, cost 1)
Changes: any location, and a Lore character can be exhausted instead of a Dwarf. (The lead later
considered going back to Dwarves only.)
> Action: Exhaust a Dwarf or [Lore] character to place 2 progress on any location (4 progress instead if it is an Underground or Mountain location).

**Boots from Erebor** (03013, neutral attachment, cost 0, Item.)
Changes: new mining response. This is the version marked "current" on Feb 10, 2020; on Feb 12 the lead
said some further suggested tweaks made it final, but no new image was posted.
> Attach to a Dwarf or Hobbit character. Limit 1 per character. Attached character gains +1 hit point.
> Response: After Boots from Erebor are discarded from the top of your deck, you may put them into play. Then, draw a card.

---------------------------------------------------------------------------------------------
## DWARROWDELF CYCLE: THE REDHORN GATE, ROAD TO RIVENDELL
---------------------------------------------------------------------------------------------

**Dúnedain Wanderer** (04029, leadership ally, cost 4, 1/2/2/3, Dúnedain. Ranger.)
Changes: cost 5 → 4, hit points 2 → 3, Secrecy 3 → 2; healing while engaged.
> Secrecy 2. Ranged. Sentinel.
> While you are engaged with an enemy, Dúnedain Wanderer gains "Response: After Dúnedain Wanderer readies, heal 1 point of damage from a character you control. Limit once per round."

**Taking Initiative** (04002, leadership event, cost 0)
Changes: new text aimed at 2-hero decks.
> Play only if you control 2 or fewer heroes.
> Action: Discard the top card of your deck to (choose 1): draw 2 cards or add 2 resources to the resource pool of a hero you control. Then, if you control 5 characters or less, deal 2 damage to an enemy in play.

**Timely Aid** (04003, leadership event, cost 3)
Changes: cost 4 → 3, Secrecy 3 → 2; searches for an ally and shuffles.
> Secrecy 2
> Action: Search the top 5 cards of your deck for an ally and put it into play. Then, shuffle your deck.

**Keeping Count** (04005, tactics attachment, cost 0, Condition.)
Changes: gains Condition trait; fetches the second copy (Feb 12 version, original wording kept).
> Attach to a hero. Limit 1 per hero. Attached hero gets +1 [A] for each resource token on another copy of Keeping Count that is above the current number of resource tokens on this card. (Limit +5 [A].)
> Response: After Keeping Count enters play, you may spend 1 resource to search your deck for another copy of Keeping Count and put it into play.
> Forced: After attached hero attacks and destroys an enemy, add a resource to this card.

**Rider of the Mark** (04033, spirit ally, cost 3, 2/2/0/2, Rohan.)
Changes: defense 1 → 0, attack 1 → 2; any player may trigger; discards a shadow card at the new owner.
> Action: Spend 1 [Spirit] resource to give control of Rider of the Mark to another player. Then, discard a shadow card from an enemy engaged with that player. Any player may trigger this action. (Limit once per round.)

**Renewed Friendship** (04007, spirit event, cost 0)
Changes: draw 1 → 2, threat -2 → -3.
> Response: After another player plays an attachment on a hero you control, you may (choose 1): ready 1 of that player's heroes, have that player draw 2 cards, or lower that player's threat by 3.

**Ravenhill Scout** (04008, lore ally, cost 3, 2/1/1/3, Dale. Scout.)
Changes: willpower 0 → 2; triggers when questing instead of by exhausting.
> Response: After Ravenhill Scout commits to the quest, move up to 2 progress tokens from one location to another location.

**Bombur** (04035, unique lore ally, cost 3, 1/1/2/3, Dwarf.)
Changes: stats 0/0/1/3 → 1/1/2/3; -2 threat instead of -1.
> Action: Exhaust Bombur to choose a location. That location gets -2 [T] until the end of the phase. (That location does not contribute its [T] instead if it is an Underground location.)

**Needful to Know** (04009, lore event, cost 2)
Changes: no threat raise to look. (A cost reduction was agreed on Feb 12 but no new image was posted.)
> Secrecy 2
> Action: Look at the top card of the encounter deck. Then, reduce your threat by X, where X is the [T] of that card.

**The End Comes** (04037, neutral event, cost 0)
Changes: completely new mining card. (Further tweaks were agreed on Feb 12, no new image.)
> Action: Shuffle the encounter discard pile into the encounter deck.
> Response: After The End Comes is discarded from the top of your deck, each player draws 2 cards and adds a resource to each of their hero's resource pools. Then, each player discards cards from the top of the encounter deck until an enemy is revealed and puts it into play engaged with them.

---------------------------------------------------------------------------------------------
## DWARROWDELF CYCLE: THE WATCHER IN THE WATER, THE LONG DARK
---------------------------------------------------------------------------------------------

**Háma** (04076, tactics hero, threat 9, 1/3/1/4, Rohan. Warrior.)
Changes: replaces the official "3 times per game" errata (May 7, second version).
> You may play [Tactics] events in your discard pile as if they were in your hand. After you play an event in this way, remove it from the game.
(First version: "You may play [Tactics] events in the victory display as if they were in your hand. After you play an event in this way, remove it from the game. / Response: After Háma is declared as an attacker, choose and discard one card from your hand to add a [Tactics] event in your discard pile to the victory display.")

**Watcher of the Bruinen** (04056, tactics ally, cost 2, 1/1/3/2, Noldor. Warrior.)
Changes: willpower 0 → 1, defense 2 → 3; can defend while exhausted.
> Sentinel
> Watcher of the Bruinen does not exhaust to defend and can defend while exhausted.
> Forced: After Watcher of the Bruinen defends, either discard it from play or discard 1 card from your hand.

**Erestor** (04077, unique leadership ally, Noldor.) Two versions, no choice made:
- Version A: cost 3, 2/0/1/3 (cost 4 → 3).
- Version B: cost 4, 3/0/2/3 (willpower and defense +1).
> Action: Choose and discard 1 card from your hand to draw 1 card. (Limit once per round.)

**Fresh Tracks** (04078, leadership event, cost 0)
Changes: cost 1 → 0. Text unchanged.
> Response: After an enemy is added to the staging area, deal 1 damage to that enemy. Players ignore that enemy while making engagement checks this round.

**Grave Cairn** (04054, leadership event, cost 1)
Changes: readies a hero and gives stats based on the lost ally's cost (May 14 version).
> Response: After an ally is discarded or destroyed, ready a hero you control. Until the end of the round, that hero gains +X [W], +X [A], and +X [D], where X is the ally's cost.

**Sword that was Broken** (04055, unique leadership attachment, cost 3, Item. Artifact.)
Changes: Dúnedain heroes only; boosts all your characters; the Aragorn bonus is now the resource icon.
> Attach to a Dúnedain hero.
> Each character you control gains +1 [W].
> If attached hero is Aragorn, he gains a [Leadership] resource icon.

**Ever My Heart Rises** (04082, unique spirit attachment, cost 1, Condition.)
Changes: cost 0 → 1, now unique; readies on any travel, threat reduction only for Underground/Mountain.
> Attach to a Dwarf character.
> Response: After you travel to a location, ready attached character. Then, if the active location is an Underground or Mountain location, lower your threat by 1.

**Out of Sight** (04081, spirit event, cost 4)
Changes: cost 5 → 4, Secrecy 3 → 2.
> Secrecy 2
> Action: Enemies engaged with you cannot attack you this phase.

**Love of Tales** (04085, lore attachment, cost 0, Condition. Song.)
Changes: any hero, Song trait, searches the top 10 for a Song, draws a card on each trigger (May 15 version).
> Attach to a hero. Limit 1 per hero.
> Response: After you play Love of Tales from your hand, search the top 10 cards of your deck for a Song card and add it to your hand.
> Response: After a Song card is played, exhaust Love of Tales to add 1 resource to attached hero's resource pool and draw 1 card.

**Short Cut** (04060, lore event, cost 0)
Changes: cost 1 → 0; Hobbit or Ranger; triggers on reveal; discards instead of reveals (May 14 version).
> Response: After a location is revealed, exhaust a Hobbit or Ranger character to shuffle that location back into the encounter deck. Then, discard 1 card from the encounter deck. If the discarded card is a location or enemy, add it to the staging area.
(Quick Ears was to get the same change, but no card was posted.)

**Warden of Healing** (04083, lore ally, cost 2, 1/0/1/1, Gondor. Healer.)
Changes: readying split off and limited to once per round.
> Action: Exhaust Warden of Healing to heal 1 damage on up to 2 different characters.
> Action: Spend 2 [Lore] resources to ready Warden of Healing. (Limit once per round.)

**Resourceful** (04062, neutral attachment, cost 3)
Changes: cost 4 → 3, Secrecy 3 → 2.
> Secrecy 2
> Attach to a hero you control.
> Attached hero collects 1 additional resource during the resource phase each round.

---------------------------------------------------------------------------------------------
## DWARROWDELF CYCLE: FOUNDATIONS OF STONE, SHADOW AND FLAME
---------------------------------------------------------------------------------------------
(Spirit Glorfindel was proposed for a nerf, then left unchanged on May 26, 2020.)

**Asfaloth** (04110, unique lore attachment, cost 2, Mount.)
Changes: nerf; Restricted except on Glorfindel; 1 progress, a second for a discarded card (May 19 version).
> Attach to a Noldor or Silvan hero or to Glorfindel. Restricted. If attached character is Glorfindel, Asfaloth loses the restricted keyword.
> Action: Exhaust Asfaloth to put 1 progress on a location in play. Then, you may discard a card from your hand to put an additional progress on that location.

**Vilya** (04137, unique neutral attachment, cost 2, Item. Artifact.)
Changes: nerf; costs 1 resource from Elrond to use the revealed card. (The draft shows trait Item instead of Ring.)
> Attach to Elrond. He gains a [Spirit] resource icon.
> Action: Exhaust Elrond and Vilya to reveal the top card of your deck. You may spend 1 resource from Elrond's resource pool to immediately play or put into play the revealed card for no cost, if able. Otherwise, move the revealed card to the bottom of your deck.

**Healing Herbs** (04109, lore attachment, cost 0, Item.)
Changes: can also go on a Healer character (May 19 version).
> Attach to a [Lore] hero or a Healer character.
> Action: Discard Healing Herbs and exhaust attached hero to heal all damage on 1 character.
(A May 19 forum reply suggested "exhaust attached character" in place of "attached hero"; the lead agreed.)

**Trollshaw Scout** (04104, tactics ally, cost 2, 1/3/0/2, Noldor. Scout.)
Changes: stats 0/2/1/2 → 1/3/0/2; can attack while exhausted.
> Ranged.
> Trollshaw Scout does not exhaust to attack and may attack while exhausted.
> Forced: After Trollshaw Scout attacks, either discard it from play or discard 1 card from your hand.

**We Are Not Idle** (04129, leadership event, cost 0)
Changes: any Dwarf characters, max 3 resources, draw only if something was exhausted.
> Action: Exhaust X Dwarf characters to add X resources to a hero's resource pool (limit 3). Then, if you exhausted at least 1 character as part of this effect, draw a card.

**Risk Some Light** (04136, lore event, cost 2)
Changes: cost 3 → 2, Secrecy 3 → 2 (May 19 version).
> Secrecy 2
> Action: Look at the top 3 cards of the encounter deck. You may select 1 card and move it to the bottom of the encounter deck. Return any unselected cards to the top of the encounter deck, in any order.

**A Elbereth! Gilthoniel!** (04132, spirit event, cost 2)
Changes: cost 4 → 2, Secrecy 4 → 2. Text unchanged.
> Secrecy 2
> Response: After a non-unique enemy attacks you, put that enemy on the bottom of the encounter deck. If your threat is lower than that enemy's engagement cost, set your threat equal to the engagement cost of that enemy.

**Heavy Stroke** (04105, tactics event, cost 1)
Changes: new text (May 19 version).
> Response: After a Dwarf character is declared as an attacker against a non-unique enemy, that enemy does not count its [D] for this attack.

**Rivendell Bow** (04057, tactics attachment, cost 1, Item. Weapon.)
Changes: "ranged attack" wording modernised; no longer needs printed ranged.
> Attach to a Noldor or Silvan character, or to Aragorn. Limit 1 per character.
> Attached character gains ranged.
> If attached character already has the ranged keyword, it gets +1 [A] when attacking an enemy not engaged with you.

**Lindon Navigator** (11009, The Grey Havens, lore ally, cost 2, 3/1/1/2, Noldor. Scout.)
Changes: willpower 2 → 3. Posted only as a matching suggestion next to Watcher and Trollshaw Scout.
> Lindon Navigator does not exhaust to commit to the quest and may commit to the quest while exhausted.
> Forced: After resolving a quest to which Lindon Navigator was committed, either discard it from play or discard 1 card from your hand.

---------------------------------------------------------------------------------------------
## THE HOBBIT BOXES
---------------------------------------------------------------------------------------------
(A small boost for Fili and Kili was floated but no card was made.)

**Óin** (132004, spirit hero, threat 8, 2/1/1/4, Dwarf.)
Changes: new action. The willpower version was preferred (Aug 20), but the limit was still open: once per
round, or discard 2 cards and keep twice per round.
> While you control at least 5 Dwarf characters, Óin gets +1 [A] and gains the [Tactics] resource icon.
> Action: Discard 1 card from the top of your deck to give Óin +1 [W] until the end of the phase. Limit twice per round.
(Rejected healing version: "Action: Discard 1 card from the top of your deck to heal 1 damage on a character you control. Limit once per round.")

**Dwalin** (132008, unique spirit ally, cost 3, 1/1/2/3, Dwarf. Warrior.)
Changes: gains Warrior trait. Text unchanged.
> Sentinel
> While you control at least 5 Dwarf characters, lower the cost to play Dwalin by 2.

**Bombur** (132005, lore hero, threat 8, 0/1/2/5, Dwarf.)
Changes: new response (Aug 20 version).
> When counting the number of Dwarf characters you control, Bombur counts as two.
> Response: After Bombur takes any amount of damage, draw a card. Limit once per phase.

**Thrór's Map** (131013, unique lore attachment, cost 1, Item. Artifact.)
Changes: answer to the official errata; +1 [W] on a Dwarf (May 26 version).
> Attach to a hero. If attached hero is a Dwarf, the attached hero gains +1 [W].
> Action: Discard Thrór's Map to choose a location in the staging area. Make that location the active location. (If there is another active location, return it to the staging area.)

**Expecting Mischief** (131018, lore event, cost 1)
Changes: a response to an enemy being revealed.
> Response: After an enemy is revealed from the encounter deck, deal 2 damage to that enemy.

**Ravens of the Mountain** (132011, lore event, cost 1)
Changes: you may discard the card you looked at (Aug 20 version).
> Action: Exhaust a hero you control to shuffle the encounter deck and look at its top card. Place progress tokens on the current quest equal to the revealed card's [T]. Then, you may either discard that card or return it to the top of the encounter deck.

**Bard the Bowman** (132003, tactics hero, threat 11, 2/3/2/4, Esgaroth. Warrior.)
Changes: modern wording. The draft image no longer shows the Ranged keyword; that looks like an oversight.
> When Bard the Bowman attacks an enemy not engaged with you, the enemy he attacks gets -2 [D] until the end of the phase.

**Great Yew Bow** (132014, tactics attachment, cost 2, Item. Weapon.)
Changes: gives attack, bonus for Dale or Esgaroth; modern wording.
> Attach to a ranged hero. Restricted. Limit 1 per hero. Attached hero gains +1 [A] (+2 [A] if attached hero has the Dale or Esgaroth trait).
> Combat Action: Choose an enemy in the staging area. Exhaust Great Yew Bow and attached hero to declare attached hero as an attacker (and resolve its attack) against that enemy.

---------------------------------------------------------------------------------------------
## HEIRS OF NÚMENOR
---------------------------------------------------------------------------------------------
(Gondorian Fire was to get the same discard-to-use change as Blood of Númenor; no card was posted.)

**Mutual Accord** (05005, leadership event, cost 0)
Changes: Planning Action with a cost reduction; lasts the round.
> Planning Action: Reduce the cost of the next Gondor or Rohan ally you play this phase by 2. Until the end of the round, each Gondor character in play gains the Rohan trait, and each Rohan character in play gains the Gondor trait.

**Wealth of Gondor** (05006, leadership event, cost 0)
Changes: any hero; draws if all your heroes are Gondor.
> Action: Add 1 resource to a hero's resource pool. Then, if each hero you control has the Gondor trait, draw a card.

**Citadel Custodian** (05004, leadership ally, cost 5, 1/0/1/3, Gondor.)
Changes: new valour action (Jan 2021; the lead asked for other ideas).
> Lower the cost to play Citadel Custodian by 1 for each Gondor ally in play.
> Valour Action: Discard Citadel Custodian to reduce the cost of the next event played this phase to 1.

**Damrod** (05010, unique spirit ally, cost 4, 1/2/2/3, Gondor. Ranger.)
Changes: hit points 2 → 3; new discard action; threat reduction moved to a leaves-play response.
> Action: Discard Damrod from play to choose a non-unique enemy in the staging area. Until the end of the round, that enemy is considered to be out of play.
> Response: When Damrod leaves play, lower your threat by 1 for each enemy in the staging area.

**Blood of Númenor** (05013, spirit attachment, cost 0, Condition.)
Changes: nerf; limit 1 per hero, discard to use.
> Attach to a Gondor or Dúnedain hero. Limit 1 per hero.
> Action: Discard Blood of Númenor to give attached hero +1 [D] for each resource in its resource pool until the end of the phase.

**Light the Beacons** (05011, spirit event, cost 5)
Changes: new text.
> Planning Action: Each player may exhaust a hero they control to look at the top 10 cards of their deck for an ally and put it into play. Each ally that enters play this way gains +2 [D] and does not exhaust to defend until the end of the round.

**Master of Lore** (05016, lore ally, cost 2, 1/0/1/1, Gondor.)
Changes: cost 3 → 2. Text unchanged.
> Action: Exhaust Master of Lore to name a card type. Lower the cost for you to play the next [Lore] card of that type by 1 until the end of the phase (to a minimum of 1).

---------------------------------------------------------------------------------------------
## AGAINST THE SHADOW CYCLE (Jan 5, 2021: the last post before the forum closed)
---------------------------------------------------------------------------------------------
Rule used for the whole cycle: "printed" is removed from the mono-sphere requirements.
(Ally Denethor was named as a card they had no idea for; no card was made.)

**Lord of Morthond** (06058, unique leadership attachment, cost 1)
Changes: no "printed"; exhaust to draw. (The draft shows trait "Item · Armor" instead of Title, probably
a template mistake.)
> Attach to a Gondor or Outlands hero.
> If each hero you control has the [Leadership] resource icon, Lord of Morthond gains: "Response: After you play a [Lore], [Spirit], or [Tactics] ally, exhaust Lord of Morthond to draw a card."

**Strength of Arms** (06034, leadership event, cost 2)
Changes: "printed" removed.
> Play only if each hero you control has the [Leadership] icon.
> Action: Ready each ally in play.

**Gaining Strength** (06003, leadership event, cost 0) Two versions:
- Version A:
> Action: Discard 2 resources from the resource pool of a hero you control to add 3 resources to that hero's resource pool. Then, if each hero you control has at least 1 resource in its resource pool, draw a card.
- Version B:
> Action: Discard 2 resources from the resource pool of a hero you control to add 3 resources to that hero's resource pool. Then, look at the top card of the encounter deck.

**Trained for War** (06036, tactics event, cost 2)
Changes: no "printed"; your characters quest with attack instead of the quest gaining Battle.
> Play only if each hero you control has the [Tactics] icon.
> Action: Until the end of the phase, if the current quest does not have siege, characters you control quest with [A] instead of [W].

**Book of Eldacar** (06059, unique tactics attachment, cost 4, Record.)
Changes: no "printed"; the event is no longer put on the bottom of your deck. The other Records get
the same change.
> Attach to a [Tactics] hero.
> Reduce the cost to play Book of Eldacar by 1 for each [Tactics] hero you control.
> Response: Discard Book of Eldacar to play any [Tactics] event in your discard pile as if it were in your hand.

**Pippin** (06056, spirit hero, threat 6, 2/1/1/2, Hobbit.) Two versions:
- Version A (threat cost 3 → 2; enemy can't leave the staging area):
> If each hero you control has the Hobbit trait, Pippin gains: "Response: After an enemy engages you, raise your threat by 2 to return it to the staging area. Until the end of the round, that enemy cannot leave the staging area."
- Version B (any enemy):
> If each hero you control has the Hobbit trait, Pippin gains: "Response: Raise your threat by 2 to choose an enemy. If that enemy is engaged with you, return it to the staging area. Until the end of the round, that enemy cannot leave the staging area."

**Minas Tirith Lampwright** (06061, spirit ally, cost 1, 1/0/1/1, Gondor. Craftsman.) Willpower 0 → 1. Two versions:
- Version A (only discarded when the guess is right):
> Response: After an encounter card with surge is revealed from the encounter deck, exhaust Minas Tirith Lampwright to name enemy, location, or treachery. If the next encounter card revealed is the named type, you may discard Minas Tirith Lampwright to discard the next card without resolving its effects.
- Version B (simple; the one the feedback favoured):
> Response: After an encounter card with surge is revealed from the encounter deck, discard Minas Tirith Lampwright to discard the next card without resolving its effects.

**Against the Shadow** (06038, spirit event, cost 2)
Changes: no "printed"; +1 [W], and willpower is added to defense.
> Play only if each hero you control has the [Spirit] icon.
> Action: Until the end of the round, each [Spirit] character gains +1 [W] and adds their [W] to their [D].

**Small Target** (06062, spirit event, cost 1)
Changes: cancels the damage if the shadow card has an effect.
> Response: After a Hobbit hero you control exhausts to defend an attack, choose another enemy engaged with you and reveal the attacking enemy's shadow card. If that shadow card has no shadow effect, resolve this enemy's attack against the chosen enemy. If that shadow card has a shadow effect, resolve this attack as normal, but cancel all damage done to the defending hero.

**Mirlonde** (06032, lore hero, threat 8, 2/2/1/3, Silvan. Scout.)
Changes: gains Scout trait; also counts Silvan heroes; extra -3 for all-Silvan; new setup ability.
> Each [Lore] or Silvan hero you control gets -1 threat cost. If each hero you control has the Silvan trait, reduce your starting threat by 3.
> Setup: Search the top 5 cards of the encounter deck for a non-unique, non-objective encounter card worth no victory points and add it to the victory display. Shuffle the encounter deck.

**Ithilien Archer** (06063, lore ally, cost 3, 1/2/1/2, Gondor. Ranger.)
Changes: plays a Trap from hand on the attacked enemy. (The draft shows the unique symbol, not mentioned in
the post.)
> Ranged.
> Response: After Ithilien Archer is declared as an attacker against an enemy, you may spend X resources to attach a Trap attachment from your hand to that enemy. X is the printed cost of the attachment.

**Harbor Master** (06039, lore ally, cost 3, 1/2/0/2, Noldor.)
Changes: new text.
> Response: After a hero you control spends a resource to trigger a card effect, add a resource to a hero's resource pool. You cannot trigger this ability if you have already triggered the ability of a Harbor Master this round.

**Ithilien Pit** (06064, lore attachment, cost 1, Trap.)
Changes: +5 engagement cost added.
> Play Ithilien Pit into the staging area unattached.
> If unattached, attach Ithilien Pit to the next eligible enemy that enters the staging area.
> Attached enemy gains +5 engagement cost. Any character may choose attached enemy as the target of an attack.

**Mithrandir's Advice** (06009, lore event, cost 1)
Changes: "printed" removed.
> Action: Draw 1 card for each [Lore] hero you control.

**Advance Warning** (06040, lore event, cost 2)
Changes: "printed" removed.
> Play only if each hero you control has the [Lore] icon.
> Action: Until the end of the phase, enemies do not make engagement checks.

**White Tower Watchman** (06041, neutral ally, cost 3, 1/0/2/3, Gondor.)
Changes: doesn't exhaust to quest with a Gondor hero.
> While you control a Gondor hero, White Tower Watchman does not exhaust to quest.
> If each hero you control belongs to the same sphere of influence, you may assign damage from undefended enemy attacks to White Tower Watchman instead of a hero you control.
