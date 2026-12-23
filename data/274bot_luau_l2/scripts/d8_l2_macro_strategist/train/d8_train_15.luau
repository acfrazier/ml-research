manifest {
    apiVersion = 2,
    name = "Quest-Gated PvE Progression Planner",
    version = "1.0.0",
    author = "progression-l2",
    description = "Unlocks combat tiers by quest completion, checks gear/stats, and dispatches PvE encounters.",
    category = "Strategist",
    tags = { "l2", "progression", "quests", "combat", "neural-combat" },
    settings = {
        minAttack = { type = "number", default = 70, min = 1, max = 99, label = "Min Attack" },
        minHp = { type = "number", default = 75, min = 10, max = 99, label = "Min Hitpoints" },
    },
    capabilities = {},
}

local phase = "QUEST_GATE"
local tier = "MID"
local lostCity = "unknown"
local dragonSlayer = "unknown"

return {
    tick = function(api: Api)
        local lc = api.questStatus("Lost City")
        local ds = api.questStatus("Dragon Slayer")
        lostCity = if lc.ok and lc.status ~= nil then lc.status else "unknown"
        dragonSlayer = if ds.ok and ds.status ~= nil then ds.status else "unknown"

        local qp = api.questProgress("Dragon Slayer")
        if qp.kind == "done" and qp.value ~= nil and qp.value.row ~= nil then
            dragonSlayer = qp.value.row.colour
        end

        phase = "STAT_GEAR_GATE"
        local atk = api.stat("Attack")
        local hp = api.stat("Hitpoints")
        if atk == nil or hp == nil or atk.base < api.settings.num("minAttack", 70) or hp.base < api.settings.num("minHp", 75) then
            api.stop("Combat stats below progression gate")
        end
        if api.equipment.count("Rune scimitar") < 1 then
            api.stop("Rune scimitar not equipped")
        end

        if api.inventory.count("Shark") < 6 then
            phase = "SUPPLY_FOOD"
            api.acquire("Shark", 4, { method = "bank" })
        end

        if lostCity == "complete" and dragonSlayer == "complete" then
            tier = "BOSS"
            phase = "NEURAL_BOSS"
            local n = api.combat.neural({ policy = "pve", stopOnNpcDead = 1158, maxTicks = 400, fleeHpPct = 35, emergencyHp = 22 })
            api.stop("Boss tier ended: " .. n.outcome)
        else
            tier = "SLAYER"
            phase = "NATIVE_FIGHT"
            local f = api.combat.fight({
                target = { npc = "Lesser demon" },
                style = "melee",
                meleeMode = "controlled",
                food = true,
                prayer = true,
                budgetTicks = 80,
            })
            api.stop("Slayer tier bout ended: " .. f.kind)
        end
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(15, 23, 42, 0.9)"
        ctx:fillRect(10, 10, 276, 82)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#60a5fa"
        ctx:fillText("PvE Roadmap [" .. tier .. " / " .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText("Lost City: " .. lostCity, 18, 48)
        ctx:fillText("Dragon Slayer: " .. dragonSlayer, 18, 66)
    end,
    onStop = function(reason: string)
        api.log("Progression Planner stopped:", reason, "tier=" .. tier)
    end,
}
