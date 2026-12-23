manifest {
    apiVersion = 2,
    name = "Kalphite Queen Neural Boss Strategist",
    version = "1.1.0",
    author = "boss-ai",
    description = "Restocks Sharks and Prayer potions, stages at KQ, and runs neural combat with ripcords.",
    category = "Strategist",
    tags = { "l2", "kq", "neural-combat", "boss" },
    settings = {
        policy = { type = "string", default = "pve", label = "Neural policy" },
        sharkTarget = { type = "number", default = 10, min = 2, max = 20, label = "Sharks per trip" },
        prayTarget = { type = "number", default = 4, min = 1, max = 10, label = "Prayer potions" },
        fleeHpPct = { type = "number", default = 35, min = 10, max = 80, label = "Flee HP %" },
    },
    capabilities = {},
}

local phase = "SUPPLY_CHECK"
local kills = 0
local flees = 0
local lastOutcome = "none"

return {
    tick = function(api: Api)
        local hp = api.stat("Hitpoints")
        local pr = api.stat("Prayer")
        if hp == nil or pr == nil or hp.base < 70 or pr.base < 43 then
            api.stop("Account does not meet KQ stat minimums")
        end

        local needShark = math.max(0, api.settings.num("sharkTarget", 10) - api.inventory.count("Shark"))
        local needPray = math.max(0, api.settings.num("prayTarget", 4) - api.inventory.count("Prayer potion(4)"))
        if needShark > 0 then
            phase = "RESTOCK_FOOD"
            local r = api.acquire("Shark", needShark, { method = "bank" })
            if not r.ok then api.stop("Out of Sharks: " .. (r.reason or r.status)) end
        end
        if needPray > 0 then
            phase = "RESTOCK_PRAY"
            local r = api.acquire("Prayer potion(4)", needPray, { method = "bank" })
            if not r.ok then api.stop("Out of Prayer pots: " .. (r.reason or r.status)) end
        end

        phase = "STAGE_LAIR"
        local walked = api.walk.near(3226, 3218, 0, 2, { allow_teleports = true })
        if not walked.ok then
            api.stop("Staging walk failed")
        end

        phase = "FIGHT_KQ"
        local res = api.combat.neural({
            policy = api.settings.str("policy", "pve"),
            stochastic = true,
            temperature = 0.85,
            stopOnNpcDead = 1160,
            maxTicks = 600,
            fleeHpPct = api.settings.num("fleeHpPct", 35),
            fleeOutOfPrayer = true,
            emergencyHp = 22,
        })
        lastOutcome = res.outcome
        if res.outcome == "target_npc_dead" then
            kills += 1
            phase = "KILL_SECURED"
            api.stop("KQ kill secured in " .. tostring(res.ticks) .. " ticks")
        elseif res.outcome == "flee" then
            flees += 1
            phase = "EMERGENCY_BANK"
            api.log("Ripcord tripped:", res.reason or "unknown")
            api.bank.openNearest()
            api.bank.depositAll()
            api.bank.close()
            api.stop("Recovered to bank after ripcord")
        else
            api.stop("Neural session ended: " .. res.outcome)
        end
    end,
    onPaint = function(ctx: PaintContext)
        local g = ctx:createLinearGradient(10, 10, 270, 84)
        g:addColorStop(0, "rgba(30, 12, 36, 0.92)")
        g:addColorStop(1, "rgba(15, 23, 42, 0.92)")
        ctx.fillStyle = g
        ctx:fillRect(10, 10, 260, 76)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#e879f9"
        ctx:fillText("KQ Neural Strategist [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#f8fafc"
        ctx:fillText(string.format("Kills:%d  Flees:%d  Last:%s", kills, flees, lastOutcome), 18, 52)
    end,
    onStop = function(reason: string)
        api.log("KQ Strategist stopped:", reason, "kills=" .. tostring(kills), "flees=" .. tostring(flees))
    end,
}
