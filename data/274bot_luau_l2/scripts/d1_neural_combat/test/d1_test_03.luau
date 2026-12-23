manifest {
    apiVersion = 2,
    name = "East Wildy Anti-PK Hybrid",
    version = "1.0.0",
    author = "carol",
    description = "East Wilderness Green Dragon anti-PK neural PvP wrapper with bank restock and duel-ring escape.",
    category = "Combat",
    tags = { "pvp", "wilderness", "dragons", "neural-combat" },
    settings = {
        temperature = { type = "number", default = 0.7, min = 0.2, max = 1.5, label = "Temperature" },
        flee_hp = { type = "number", default = 35, min = 10, max = 80, label = "Flee HP %" },
    },
    capabilities = {},
}

local WILDY_OPTS = { allow_wilderness = true, allowDangerZones = true }

local function escapeEastWildy(api: Api)
    if api.inventory.count("Ring of dueling(8)") > 0 then
        api.interact.heldByName("Ring of dueling(8)", "Rub")
        for _ = 1, 4 do
            api.wait()
            api.dialog.answer(1)
        end
    end
    local _, z, _ = api.status.tile()
    if z ~= nil and z > 3520 then
        api.walk.near(3094, 3493, 0, 3, WILDY_OPTS)
    end
    api.interface.button(5621)
    api.interface.button(5622)
end

return {
    tick = function(api: Api)
        if api.inventory.count("Shark") < 4 and api.bank.openNearest().status == "done" then
            api.bank.withdraw("Shark", "Withdraw-5")
            api.bank.close()
        end
        api.walk.to(3340, 3670, 0, WILDY_OPTS)
        local res = api.combat.neural({
            policy = "pvp",
            stochastic = true,
            temperature = api.settings.num("temperature", 0.7),
            maxTicks = 180,
            fleeHpPct = math.floor(api.settings.num("flee_hp", 35)),
            fleeOutOfPrayer = true,
            emergencyHp = 22,
            lockEquipSwitches = false,
        })
        api.log("East Wildy anti-PK:", res.outcome, res.reason or "")
        if res.outcome == "flee" or res.outcome == "max_ticks" then
            escapeEastWildy(api)
            api.stop("Returned safely from East Wildy")
        end
        api.wait()
    end,
}
