manifest {
    apiVersion = 2,
    name = "Full-Lifecycle L2 Account Strategist",
    version = "2.0.0",
    author = "l2-architect",
    description = "Hierarchical L2 strategist uniting audit, feasibility, procurement, skilling, neural combat, and team signals.",
    category = "Strategist",
    tags = { "l2", "macro", "neural-combat", "gathering", "team" },
    settings = {
        miningGoal = { type = "number", default = 70, min = 1, max = 99, label = "Mining milestone" },
        foodGoal = { type = "number", default = 8, min = 2, max = 20, label = "Shark target" },
        team = { type = "string", default = "alice,bob,carol,dave", label = "Team roster" },
    },
    capabilities = {},
}

local phase = "1_AUDIT"
local audit = { mining = 0, hp = 0, bankSharks = 0, freeSlots = 0, scimitar = 0, ds = "unknown" }
local xpGained = 0
local bossOutcome = "none"

return {
    tick = function(api: Api)
        phase = "1_AUDIT"
        api.team.join({ "alice", "bob", "carol", "dave" })
        local mn = api.stat("Mining")
        local hp = api.stat("Hitpoints")
        audit.mining = if mn ~= nil then mn.base else 0
        audit.hp = if hp ~= nil then hp.base else 0
        audit.bankSharks = api.bank.count("Shark") or 0
        audit.freeSlots = api.inventory.free()
        audit.scimitar = api.equipment.count("Rune scimitar")
        local ds = api.questStatus("Dragon Slayer")
        audit.ds = if ds.ok and ds.status ~= nil then ds.status else "unknown"
        api.team.signal("phase", "audit", { scope = "member" })

        phase = "2_FEASIBILITY"
        local needFood = math.max(0, api.settings.num("foodGoal", 8) - api.inventory.count("Shark"))
        local plan = api.can_acquire("Shark", math.max(1, needFood), { method = "bank" })
        if not plan.ok then api.stop("Infeasible Shark supply") end

        phase = "3_PROCURE"
        if needFood > 0 then
            api.acquire("Shark", needFood, { method = "bank" })
        end
        api.shop.buy({ keeper = "Shop keeper", item = "Feather", quantity = 20 })

        phase = "4_GATHER_AND_FIGHT"
        if audit.mining < api.settings.num("miningGoal", 70) then
            local g = api.gather.run({ skill = "Mining", disposition = "Bank", bank = "Nearest" })
            if g.kind == "done" and g.value ~= nil and g.value.counts ~= nil then
                xpGained += g.value.counts.xp
            end
        end
        local n = api.combat.neural({
            policy = "pve",
            stopOnNpcDead = 1158,
            maxTicks = 300,
            fleeHpPct = 35,
            fleeOutOfPrayer = true,
            emergencyHp = 22,
        })
        bossOutcome = n.outcome

        phase = "5_BROADCAST"
        api.team.signal("phase", "cycle_complete", { scope = "team", latch = false })
        api.stop("Full L2 cycle complete: boss=" .. bossOutcome)
    end,
    onPaint = function(ctx: PaintContext)
        local bg = ctx:createLinearGradient(10, 10, 310, 100)
        bg:addColorStop(0, "rgba(15, 23, 42, 0.94)")
        bg:addColorStop(1, "rgba(30, 41, 59, 0.94)")
        ctx.fillStyle = bg
        ctx:fillRect(10, 10, 300, 92)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#38bdf8"
        ctx:fillText("L2 Strategist | Phase: " .. phase, 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(string.format("Min:%d HP:%d Free:%d Gear:%d", audit.mining, audit.hp, audit.freeSlots, audit.scimitar), 18, 50)
        ctx:fillText(string.format("BankShark:%d DS:%s", audit.bankSharks, audit.ds), 18, 68)
        ctx:fillText(string.format("XP:+%d | Boss:%s", xpGained, bossOutcome), 18, 86)
    end,
    onStop = function(reason: string)
        api.log("L2 Strategist finished:", reason, "xp=" .. tostring(xpGained), "boss=" .. bossOutcome)
    end,
}
