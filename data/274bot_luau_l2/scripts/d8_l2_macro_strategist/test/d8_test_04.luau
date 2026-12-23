manifest {
    apiVersion = 2,
    name = "Squad Raid Commander Strategist",
    version = "1.0.0",
    author = "raid-commander",
    description = "Leads a 4-account neural boss raid across gear audit, supply procurement, staging, and extraction.",
    category = "Strategist",
    tags = { "l2", "raid", "team", "neural-combat", "macro" },
    settings = {
        team = { type = "string", default = "alice,bob,carol,dave", label = "Raid roster" },
        sharkMin = { type = "number", default = 8, min = 2, max = 20, label = "Raid Sharks" },
    },
    capabilities = {},
}

local phase = "ROSTER"
local squadSize = 0
local isLead = false
local squadPhase = "init"
local raidResult = "pending"

return {
    tick = function(api: Api)
        api.team.join({ "alice", "bob", "carol", "dave" })
        local ts = api.team.state()
        if ts ~= nil then
            squadSize = ts.size
            isLead = ts.isLeader
        end

        phase = "GEAR_AUDIT"
        if api.equipment.count("Rune scimitar") < 1 or api.inventory.free() < 2 then
            api.stop("Member failed gear or bag space check")
        end

        local need = math.max(0, api.settings.num("sharkMin", 8) - api.inventory.count("Shark"))
        if need > 0 then
            phase = "SUPPLY_PLAN"
            local plan = api.can_acquire("Shark", need, { method = "bank" })
            if not plan.ok then api.stop("Raid supply infeasible") end
            phase = "SUPPLY_ACQ"
            api.acquire("Shark", need, { method = "bank" })
        end

        phase = "STAGE"
        api.team.signal("stage", "staged", { scope = "member" })
        if isLead then
            api.team.signal("phase", "engage", { scope = "team", latch = true })
        end
        local sp = api.team.get("phase", "team")
        squadPhase = if type(sp) == "string" then sp else "hold"

        local walked = api.walk.near(3226, 3218, 0, 2)
        if not walked.ok then api.stop("Failed to reach raid staging tile") end

        phase = "RAID_COMBAT"
        local res = api.combat.neural({
            policy = "pve",
            stochastic = true,
            temperature = 0.85,
            stopOnNpcDead = 1158,
            maxTicks = 500,
            fleeHpPct = 30,
            fleeOutOfPrayer = true,
            emergencyHp = 22,
        })
        raidResult = res.outcome

        phase = "EXTRACT"
        api.team.signal("phase", "extract", { scope = "team", latch = false })
        api.team.leave()
        api.stop("Raid concluded: " .. raidResult)
    end,
    onPaint = function(ctx: PaintContext)
        local g = ctx:createLinearGradient(10, 10, 290, 10)
        g:addColorStop(0, "rgba(30, 27, 75, 0.94)")
        g:addColorStop(1, "rgba(15, 23, 42, 0.94)")
        ctx.fillStyle = g
        ctx:fillRect(10, 10, 280, 82)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#a5b4fc"
        ctx:fillText("Raid Commander [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#f8fafc"
        ctx:fillText(string.format("Squad:%d Lead:%s Team:%s", squadSize, tostring(isLead), squadPhase), 18, 50)
        ctx:fillText("Result: " .. raidResult, 18, 70)
    end,
    onStop = function(reason: string)
        api.log("Raid Commander stopped:", reason, "result=" .. raidResult, "squad=" .. tostring(squadSize))
    end,
}
