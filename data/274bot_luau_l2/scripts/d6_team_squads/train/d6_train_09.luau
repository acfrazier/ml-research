--!nonstrict
manifest {
    apiVersion = 2,
    name = "Squad Supply Runner",
    version = "1.0.0",
    author = "274bot",
    description = "Role 1 banks and runs food to camp while teammates publish supply-need telemetry.",
    category = "Team",
    tags = { "team", "runner", "supplies", "bank" },
    settings = {
        lowFoodThreshold = { type = "number", default = 4, min = 1, max = 20, label = "Low food threshold" },
    },
    capabilities = {},
}

local ROSTER = { "alice", "bob", "carol", "dave" }
local CAMP = { x = 3225, z = 3219, level = 0 }

return {
    tick = function(api: Api)
        if not api.team.join(ROSTER) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("team unavailable")
        end

        local sharks = api.inventory.count("Shark")
        local thresh = api.settings.num("lowFoodThreshold", 4)
        api.team.signal("supplies", {
            role = st.role,
            sharks = sharks,
            needsSupply = sharks < thresh,
        }, { scope = "member" })

        if st.role == 1 then
            local bankRes = api.bank.openNearest()
            if bankRes.status == "done" then
                api.bank.close()
            end
            api.team.signal("supply_eta", 15, { scope = "team", latch = true })
            local w = api.walk.to(CAMP.x, CAMP.z, CAMP.level)
            if w.ok then
                api.team.signal("supply_eta", 0, { scope = "team", latch = true })
            end
        else
            local w = api.walk.to(CAMP.x + st.role, CAMP.z, CAMP.level)
            if w.failed then
                api.stop("camp hold failed")
            end
            api.log("holding camp, eta=" .. tostring(api.team.get("supply_eta", "team")))
        end

        api.wait()
        api.team.signal("supplies", nil)
        api.wait()
        api.stop("supply cycle done")
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
