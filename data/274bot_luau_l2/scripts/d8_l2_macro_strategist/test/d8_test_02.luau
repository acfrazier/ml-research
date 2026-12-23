manifest {
    apiVersion = 2,
    name = "Neural PvE Ripcord and Recovery Manager",
    version = "1.0.0",
    author = "ripcord-l2",
    description = "Restocks supplies, runs neural PvE with triple ripcords, and executes bank recovery on flee.",
    category = "Strategist",
    tags = { "l2", "neural-combat", "ripcord", "recovery" },
    settings = {
        sharks = { type = "number", default = 8, min = 2, max = 20, label = "Shark count" },
        fleeHpPct = { type = "number", default = 35, min = 15, max = 75, label = "Ripcord HP %" },
        emergencyHp = { type = "number", default = 20, min = 10, max = 60, label = "Emergency HP" },
    },
    capabilities = {},
}

local phase = "VITALS"
local hpLvl = 0
local prayLvl = 0
local lastOutcome = "pending"
local ripcordReason = "none"

return {
    tick = function(api: Api)
        local hp = api.stat("Hitpoints")
        local pr = api.stat("Prayer")
        hpLvl = if hp ~= nil then hp.level else 0
        prayLvl = if pr ~= nil then pr.level else 0

        local needFood = math.max(0, api.settings.num("sharks", 8) - api.inventory.count("Shark"))
        if needFood > 0 then
            phase = "ACQUIRE_FOOD"
            local r = api.acquire("Shark", needFood, { method = "bank" })
            if not r.ok then api.stop("Bank out of Sharks") end
        end

        if api.inventory.count("Prayer potion(4)") < 2 then
            phase = "ACQUIRE_PRAY"
            api.acquire("Prayer potion(4)", 2, { method = "bank" })
        end

        phase = "STAGE"
        local walked = api.walk.near(3224, 3218, 0, 2)
        if not walked.ok then api.stop("Could not stage for fight") end

        phase = "NEURAL_PVE"
        local out = api.combat.neural({
            policy = "pve",
            stochastic = true,
            temperature = 0.9,
            maxTicks = 400,
            fleeHpPct = api.settings.num("fleeHpPct", 35),
            fleeOutOfPrayer = true,
            emergencyHp = api.settings.num("emergencyHp", 20),
        })
        lastOutcome = out.outcome
        if out.outcome == "flee" then
            ripcordReason = out.reason or "unknown"
            phase = "BANK_RECOVER"
            local o = api.bank.openNearest()
            if o.status == "done" then
                api.bank.depositAll()
                api.bank.close()
            end
            api.stop("Banked safely after ripcord: " .. ripcordReason)
        end
        phase = "FINISHED"
        api.stop("Neural PvE settled: " .. lastOutcome)
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(18, 16, 30, 0.9)"
        ctx:fillRect(10, 10, 272, 78)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#f472b6"
        ctx:fillText("Neural Ripcord Mgr [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#f1f5f9"
        ctx:fillText(string.format("HP:%d Pray:%d | Out:%s", hpLvl, prayLvl, lastOutcome), 18, 50)
        ctx:fillText("Ripcord reason: " .. ripcordReason, 18, 68)
    end,
    onStop = function(reason: string)
        api.log("Ripcord Manager stopped:", reason, "outcome=" .. lastOutcome, "ripcord=" .. ripcordReason)
    end,
}
